/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"

#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_QK_HPP
#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_QK_DN_HPP
#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_PV_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "fwd_resource.hpp"
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_SOFTMAX_HIGH_PREC_HPP
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_RESCALE_O_HPP
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

#include "tla/tensor.hpp"
#include "tla/layout.hpp"

#include "kernel_common.hpp"
#include "fa_block.h"
#include "rescale_o.hpp"
#include "online_softmax.hpp"
#include "init_outputs.hpp"
#include "qk_matmul.hpp"
#include "qk_matmul_DN.hpp"
#include "pv_matmul.hpp"
#include "tilingdata.h"
#include "fd_combine.hpp"

using namespace Catlass;
using namespace tla;

static constexpr uint32_t PRE_LAUNCH = 2;
static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
static constexpr uint32_t UB_S_BUF_STAGES = 2;
// One descriptor per in-flight kv tile: tile i is described when its QK is
// issued and consumed PRE_LAUNCH steps later, possibly inside a later task.
static constexpr uint32_t PV_DESC_SLOTS = PRE_LAUNCH + 2;

template <class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV, class EpilogueRescaleO, Format qFormat,
          Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape, MaskCategory maskCategory,
          CacheLayout cacheLayout, bool IsDN, bool LseMode>
class FAIKernel950 {
  public:
    using ArchTag = typename BlockMmadQK::ArchTag;

    using ElementQ = std::conditional_t<IsDN, typename BlockMmadQK::ElementB, typename BlockMmadQK::ElementA>;
    using ElementK = std::conditional_t<IsDN, typename BlockMmadQK::ElementA, typename BlockMmadQK::ElementB>;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename BlockMmadQK::ElementA;
    using ElementMask = typename EpilogueOnlineSoftmax::ElementMask;

    using LayoutQ = std::conditional_t<IsDN, layout::ColumnMajor, layout::RowMajor>;
    using LayoutK = std::conditional_t<IsDN, layout::RowMajor, layout::ColumnMajor>;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutMask = layout::RowMajor;

    uint32_t otmpStages_ = 2U;
    bool hasSeqUsedQ = false;
    bool hasSeqUsedKv = false;

    __aicore__ inline FAIKernel950() {}

    // Per-task parameters that survive until the task's delayed PV / rescale
    // completes, split by core type so Cube and Vector only store fields they read.
    struct PvTaskDesc {
#ifdef __DAV_CUBE__
        uint64_t gmOffsetV;
        uint64_t blockBOffset;
        uint32_t kShapeRow;
        uint32_t vShapeCol;
        uint32_t kvNumTokens;
        uint32_t rowNum;
        uint32_t rowNumRound;
        uint32_t segmentRows;
        uint32_t segmentCount;
        int64_t vHeadStride;
#endif
#ifdef __DAV_VEC__
        uint64_t gmOffsetO;
        uint64_t lseOffset;
        uint32_t strideO;
        uint32_t oHeadStride;
        uint32_t lseHeadStride;
        uint32_t rowNum;
        uint32_t kvSLoopCount;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
        uint32_t statsSlot;
        uint32_t fullyMaskedRowsPerHead;
        uint32_t partialId;
        int32_t delStartRow;
        int32_t delEndRow;
        uint32_t qSeqlen;
        uint32_t qSTileStart;
        bool writePartial;
#endif
    };

    // One descriptor per issued KV tile, consumed later in FIFO order.
    struct PvTileDesc {
        uint32_t kvSTileSizeAct;
#ifdef __DAV_CUBE__
        uint32_t kvSTileIdx;
        int32_t physicalPage;
        uint16_t pageOffset;
        uint16_t taskSlot;
#else
        uint32_t relIdx;
        uint32_t taskSlot;
#endif
    };
#ifdef __DAV_CUBE__
    static_assert(sizeof(PvTileDesc) == 16);
    static_assert(PV_DESC_SLOTS <= UINT16_MAX);
#endif

    // *Used* lengths from seqused when provided; cu stays the region layout.
    __aicore__ inline int64_t GetQSeqLen(uint32_t bIdx, uint32_t maxQSeqlen, AscendC::GlobalTensor<int32_t>& gQSeq,
                                         AscendC::GlobalTensor<int32_t>& gSeqUsedQ) const
    {
        if constexpr (qFormat == Format::TND) {
            if (hasSeqUsedQ) {
                return static_cast<int64_t>(gSeqUsedQ.GetValue(bIdx));
            }
            return static_cast<int64_t>(gQSeq.GetValue(bIdx + 1) - gQSeq.GetValue(bIdx));
        }
        return static_cast<int64_t>(maxQSeqlen);
    }

    __aicore__ inline int64_t GetKvSeqLen(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gKvSeq,
                                          AscendC::GlobalTensor<int32_t>& gSeqUsedKv) const
    {
        if constexpr (kvFormat == Format::BNSD) {
            // BNSD KV is indexed per (batch, head) with the allocated plane length;
            // never use the TND cumulative-length differencing.
            if (hasSeqUsedKv) {
                return static_cast<int64_t>(gSeqUsedKv.GetValue(bIdx));
            }
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        } else if constexpr (kvFormat == Format::TND) {
            if (hasSeqUsedKv) {
                return static_cast<int64_t>(gSeqUsedKv.GetValue(bIdx));
            }
            if constexpr (kvcacheType == CacheMode::normalCache) {
                return static_cast<int64_t>(gKvSeq.GetValue(bIdx + 1) - gKvSeq.GetValue(bIdx));
            }
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        } else {
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        }
    }

    template <bool FusedGroups>
    __aicore__ inline fa950_task::Shape GetBatchTaskShape(const __gm__ FAInferTilingData& tiling, uint32_t qLength,
                                                          uint32_t heads, uint32_t kvHeads, uint32_t qTile,
                                                          uint32_t batch, uint32_t cores, bool tinyKvFusion,
                                                          bool allowCachedShape) const
    {
        constexpr bool fixedLayout = qFormat != Format::TND;
        if constexpr (!FusedGroups) {
            constexpr uint32_t flags =
                FIRST_BATCH_SHAPE_VALID | (fixedLayout ? FIRST_BATCH_SHAPE_FIXED_LAYOUT : 0U);
            const __gm__ FirstBatchShape& seed = tiling.firstBatchShape;
            if (allowCachedShape && tiling.firstBatchShapeFlags == flags && seed.qSeqlen == qLength) {
                const uint32_t fullBlocks = seed.fullBlocks;
                const uint32_t fullTasks = fullBlocks * heads;
                const uint32_t tailRows = qLength - fullBlocks * qTile;
                const uint32_t tailHeadTasks = seed.tailHeadTasks;
                return {fullBlocks, 1U, heads, fullTasks, tailRows, seed.tailHeadTile, tailHeadTasks,
                        fullTasks + tailHeadTasks};
            }
        }
        return fa950_task::MakeShape(qLength, heads, kvHeads, qTile, batch, cores, fixedLayout, false, FusedGroups,
                                     tinyKvFusion);
    }

    template <bool FusedGroups = false, bool AllowD512 = true, bool AllowFD = true>
    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        RunImpl<FusedGroups, AllowD512, AllowFD>(params);
    }

    template <bool FusedGroups = false, bool AllowD512 = true, bool AllowFD = true>
    __aicore__ inline void RunImpl(FAIKernelParams const& params)
    {
        const __gm__ FAInferTilingData* faiTilingData =
            reinterpret_cast<const __gm__ FAInferTilingData*>(params.tiling);
        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
        AscendC::GlobalTensor<int32_t> gActualQseqlen;
        gActualQseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualQseqlen);
        AscendC::GlobalTensor<int32_t> gActualKvseqlen;
        gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualKvseqlen);
        AscendC::GlobalTensor<int32_t> gSeqUsedQ;
        gSeqUsedQ.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedQ);
        AscendC::GlobalTensor<int32_t> gSeqUsedKv;
        gSeqUsedKv.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedKv);
        hasSeqUsedQ = params.seqUsedQ != nullptr;
        hasSeqUsedKv = params.seqUsedKv != nullptr;
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.lse);
        AscendC::GlobalTensor<ElementMask> gMask;
        gMask.SetGlobalBuffer((__gm__ ElementMask*)params.mask);
        //tiling data

        const uint32_t batchCount = faiTilingData->batch;
        const uint32_t qHeads = faiTilingData->numHeads;
        const uint32_t kvHeads = faiTilingData->kvHeads;
        const uint32_t embed = faiTilingData->embeddingSize;
        const uint32_t embedV = faiTilingData->embeddingSizeV;
        const uint32_t firstBatchTaskNum = faiTilingData->firstBatchTaskNum;
        const uint32_t totalTaskNum = faiTilingData->totalTaskNum;
        const float scaleValue = params.scaleValue;
        const float softcapValue = params.softcapValue;
        // base tile info
        const uint32_t qBaseTile = faiTilingData->qBaseTile;
        const uint32_t kvBaseTile = faiTilingData->kvBaseTile;
        const uint32_t maxNumBlocksPerBatch = params.maxNumBlocksPerBatch;
        const uint32_t blockSize = faiTilingData->blockSize;
        const uint32_t numBlocks = params.numBlocks;
        const uint32_t qkL1TileM = faiTilingData->qkL1TileM;
        const uint32_t qkL1TileN = faiTilingData->qkL1TileN;
        const uint32_t qkL1TileKLeft = faiTilingData->qkL1TileKLeft;
        const uint32_t qkL1TileKRight = faiTilingData->qkL1TileKRight;
        const uint32_t pvL1TileM = faiTilingData->pvL1TileM;
        const uint32_t pvL1TileN = faiTilingData->pvL1TileN;
        const uint32_t pvL1TileKLeft = faiTilingData->pvL1TileKLeft;
        const uint32_t pvL1TileKRight = faiTilingData->pvL1TileKRight;
        const uint32_t qL1BufNum = faiTilingData->qL1BufNum;
        const uint32_t kL1BufNum = faiTilingData->kL1BufNum;
        const uint32_t vL1BufNum = faiTilingData->vL1BufNum;
        const uint32_t pL1BufNum = faiTilingData->pL1BufNum;
        const int64_t windowSizeLeft = faiTilingData->windowSizeLeft;
        const int64_t windowSizeRight = faiTilingData->windowSizeRight;
        const uint32_t flashDecodeFlag = AllowFD ? faiTilingData->flashDecodeFlag : 0U;
        const uint32_t fdCombineTaskNum = AllowFD ? faiTilingData->fdCombineTaskNum : 0U;
        const uint32_t fdRowCapacity = AllowFD ? faiTilingData->fdRowCapacity : 0U;
        const uint32_t fdLseSubStride = AllowFD ? faiTilingData->fdLseSubStride : 0U;

        auto pvL1AddrStart_ = qkL1TileM * qkL1TileKLeft * qL1BufNum * sizeof(ElementQ) +
                              qkL1TileKRight * qkL1TileN * kL1BufNum * sizeof(ElementK);
        const uint32_t pvL1StrideBytes = pvL1TileM * pvL1TileKLeft * sizeof(ElementP);
        const auto ubPlan = fa950_plan::KernelUbPlan(embedV, qBaseTile);
        otmpStages_ = ubPlan.otmpStages;
        const uint32_t ubSRoundTile = 128;

        Gemm::Block::BlockMmadQKTileHelper qkL1TileHelper(qkL1TileM, qkL1TileN, qkL1TileKLeft, qkL1TileKRight,
                                                          qL1BufNum, kL1BufNum);
        Gemm::Block::BlockMmadPVTileHelper pvL1TileHelper(pvL1TileM, pvL1TileN, pvL1TileKLeft, pvL1TileKRight,
                                                          pL1BufNum, vL1BufNum);

        const uint32_t qkL0ATotalStages = CeilDiv(Q_M_TILE_MAX, BlockMmadQK::L0_TILE_M) * CeilDiv(embed, BlockMmadQK::L0_TILE_K);
        const uint32_t qkL0BTotalStages = CeilDiv(kvBaseTile, BlockMmadQK::L0_TILE_N) * CeilDiv(embed, BlockMmadQK::L0_TILE_K);
        const uint32_t pvL0ATotalStages =
            CeilDiv(Q_M_TILE_MAX, BlockMmadPV::L0_TILE_M) * CeilDiv(kvBaseTile, BlockMmadPV::L0_TILE_K);
        const uint32_t pvL0BTotalStages = CeilDiv(kvBaseTile, BlockMmadPV::L0_TILE_K) * CeilDiv(embedV, BlockMmadPV::L0_TILE_N);

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        InitSyncFlags<4, 4, 4>();
#ifdef __DAV_CUBE__
        coreIdx = AscendC::GetBlockIdx();
        BlockMmadQK blockMmadQK(resource, qkL1TileHelper);
        BlockMmadPV blockMmadPV(resource, pvL1AddrStart_, pvL1TileHelper);
        blockMmadQK.SetPageStride(params.storage.keyPageStride);
        blockMmadPV.SetPageStride(params.storage.valuePageStride);
        constexpr bool standardPaged =
            kvcacheType == CacheMode::pagedCache && kvcacheShape == PageShape::BnBsND &&
            cacheLayout == CacheLayout::nd && !BlockMmadPV::FULL_QUANT_FP8;
        const uint32_t pageMask = blockSize - 1U;
        // The masked QK copy uses a 128-token base tile to index the page table.
        const bool sharePage = standardPaged && blockSize != 0U && (blockSize & pageMask) == 0U &&
                               blockSize <= (1U << 16U) && kvBaseTile != 0U &&
                               kvBaseTile <= BlockMmadQK::L0_TILE_N && kvBaseTile <= blockSize &&
                               (IsDN || kvBaseTile == 128U) && blockSize % kvBaseTile == 0U;
        const uint32_t pageShift = sharePage ? 63U - AscendC::CountLeadingZero(blockSize) : 0U;
#endif

#ifdef __DAV_VEC__
        AscendC::GlobalTensor<float> gPartialLse;
        AscendC::GlobalTensor<float> gPartialO;
        // Rescale takes the tensor handles by value even when partial output is disabled.
        __gm__ float* partialLse = nullptr;
        __gm__ float* partialO = nullptr;
        if constexpr (AllowFD) {
            if (flashDecodeFlag != 0U) {
                partialLse = reinterpret_cast<__gm__ float*>(params.workSpace + faiTilingData->fdPartialLseOffset);
                partialO = reinterpret_cast<__gm__ float*>(params.workSpace + faiTilingData->fdPartialOOffset);
            }
        }
        gPartialLse.SetGlobalBuffer(partialLse, 0U);
        gPartialO.SetGlobalBuffer(partialO, 0U);
        const uint32_t subBlockNum = AscendC::GetSubBlockNum();
        coreIdx = subBlockNum == 2U ? coreIdx >> 1U : coreIdx / subBlockNum;
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, ubPlan, scaleValue, softcapValue);
        EpilogueRescaleO epilogueRescaleO(resource, ubPlan);
        // Plan-based buffers only for plans that carry a dedicated LSE scratch
        // (D512); every legacy plan keeps the established fixed offsets.
        Epilogue::Block::InitOutputs950<ArchTag, ElementO> initOutputs(resource, ubPlan);
#endif

        int64_t strideQ = 0;
        int64_t strideO = 0;
        int64_t strideK = 0;
        int64_t strideV = 0;
        // Per-head element distances. For BSND the head plane is D wide and the
        // token stride is H*D; for BNSD each head plane is S_alloc*D wide and
        // the token stride is D.
        int64_t qHeadStride = 0;
        int64_t oHeadStride = 0;
        int64_t kvHeadStrideK = 0;
        int64_t kvHeadStrideV = 0;
        int64_t kvNumTokens = 0;
        if constexpr (kvFormat == Format::TND && kvcacheType == CacheMode::normalCache) {
            kvNumTokens = gActualKvseqlen.GetValue(batchCount);
        } else if constexpr (cacheLayout != CacheLayout::nd) {
            kvNumTokens = gActualKvseqlen.GetValue(batchCount - 1);
        }
        // int64_t kvNumTokens = gActualKvseqlen.GetValue(batchCount - 1); // used for TND_NZ

        if constexpr (qFormat == Format::BNSD) {
            strideQ = embed;
            qHeadStride = static_cast<int64_t>(faiTilingData->maxQSeqlen) * embed;
        } else {
            strideQ = qHeads * embed;
            qHeadStride = embed;
        }
        // Q/K/V are read with the input layout's strides (BNSD stays zero-copy),
        // but O is always addressed with BSND semantics so the returned tensor is
        // a contiguous (B, S, H, D) block regardless of the input layout. The
        // head plane is D wide and the token stride is H*D in BSND.
        strideO = qHeads * embedV;
        oHeadStride = embedV;
        kvHeadStrideK = embed;
        kvHeadStrideV = embedV;
        if constexpr (cacheLayout == CacheLayout::nd) {
            if constexpr (kvFormat == Format::BNSD) {
                strideK = embed;
                strideV = embedV;
                kvHeadStrideK = static_cast<int64_t>(params.kvSeqlenAllocated) * embed;
                kvHeadStrideV = static_cast<int64_t>(params.kvSeqlenAllocated) * embedV;
            } else {
                strideK = kvHeads * embed;
                strideV = kvHeads * embedV;
            }
        } else {
            strideK = 16;
            strideV = 16;
        }

        if constexpr (kvcacheType == CacheMode::pagedCache && cacheLayout == CacheLayout::nd) {
            strideK = params.storage.keyTokenStride;
            strideV = params.storage.valueTokenStride;
            kvHeadStrideK = params.storage.keyHeadStride;
            kvHeadStrideV = params.storage.valueHeadStride;
        }

        uint32_t embedVRound = RoundUp(embedV, 16);
        const uint32_t groupSize = qHeads / kvHeads;
        const bool groupIsPow2 = groupSize != 0U && (groupSize & (groupSize - 1U)) == 0U;
        const uint32_t groupShift = groupIsPow2 ? 63U - AscendC::CountLeadingZero(groupSize) : 0U;
        const bool kvTileIsPow2 = kvBaseTile != 0U && (kvBaseTile & (kvBaseTile - 1U)) == 0U;
        const uint32_t kvTileShift = kvTileIsPow2 ? 63U - AscendC::CountLeadingZero(kvBaseTile) : 0U;
        // Exact D512 (Dq=Dk=Dv=512): single-slot Q/K/V L1, LO128/GO512 UB plan,
        // positional causal/SWA mask and four-piece PV delivery. Every branch
        // below keys on the tiling fields, which Host and AICPU write jointly.
        const bool d512 = AllowD512 && fa950_plan::IsD512(embed, embedV) && qBaseTile == Q_M_TILE_MAX;
        int64_t qTokStart = 0;
        int64_t qBOffset = 0;
        int64_t kBOffset = 0;
        int64_t vBOffset = 0;
        int64_t oBOffset = 0;
        int64_t blockBOffset = 0;
        uint32_t taskBegin = coreIdx;
        uint32_t taskEnd = totalTaskNum;
        uint32_t taskStep = coreNum;
        int32_t fdBaseTaskStart = -1;
        int32_t fdBaseTaskEnd = -1;
        int32_t fdFirstKvTileStart = -1;
        int32_t fdLastKvTileEnd = -1;
        if constexpr (AllowFD) {
            if (AllowFD && flashDecodeFlag != 0U) {
                fdBaseTaskStart = faiTilingData->fdDecodeSchedules[coreIdx].baseTaskStart;
                fdBaseTaskEnd = faiTilingData->fdDecodeSchedules[coreIdx].baseTaskEnd;
                fdFirstKvTileStart = faiTilingData->fdDecodeSchedules[coreIdx].firstKvTileStart;
                fdLastKvTileEnd = faiTilingData->fdDecodeSchedules[coreIdx].lastKvTileEnd;
                taskBegin = static_cast<uint32_t>(fdBaseTaskStart);
                taskEnd = static_cast<uint32_t>(fdBaseTaskEnd);
                taskStep = 1U;
            }
        }
        uint32_t preTotalTaskNum = 0;
        uint32_t curBatch = 0;
        uint32_t cachedBatch = 0xFFFFFFFFU;
        uint32_t curTotalTaskNum = firstBatchTaskNum;
        int64_t qSeqlen = 0;
        int64_t kvSeqlen = 0;
        // Fast O(1) wave-0 batch jump using Host/AICPU precomputed per-core start state.
        const bool useCoreStart = (flashDecodeFlag == 0U) && (faiTilingData->coreStartValid != 0U) &&
                                  (coreIdx < MAX_CORE_START_NUM) && (taskBegin < taskEnd);
        if (useCoreStart) {
            const __gm__ CoreStartInfo& cs = faiTilingData->coreStarts[coreIdx];
            curBatch = cs.startBatch;
            preTotalTaskNum = cs.preTotalTaskNum;
            curTotalTaskNum = cs.curTotalTaskNum;
            qSeqlen = static_cast<int64_t>(cs.qSeqlen);
            if (!hasSeqUsedQ && !hasSeqUsedKv) {
                if constexpr (qFormat == Format::BNSD) {
                    qBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(qHeads) * qHeadStride;
                    oBOffset =
                        static_cast<int64_t>(curBatch) * static_cast<int64_t>(faiTilingData->maxQSeqlen) * strideO;
                } else {
                    qTokStart = static_cast<int64_t>(cs.qTokenOffset);
                    qBOffset = qTokStart * strideQ;
                    oBOffset = qTokStart * strideO;
                }
                if constexpr (kvcacheType == CacheMode::pagedCache) {
                    blockBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(maxNumBlocksPerBatch);
                    kvSeqlen = static_cast<int64_t>(cs.kvSeqlen);
                    cachedBatch = curBatch;
                }
            }
        } else if (taskBegin < taskEnd) {
            qSeqlen = GetQSeqLen(curBatch, faiTilingData->maxQSeqlen, gActualQseqlen, gSeqUsedQ);
        }
        // Shared host/AICore decomposition: one geometry struct per batch, so
        // the task loop only decodes indexes instead of recomputing the tile
        // rules on every core and every task.
        // Short-KV (single KV tile per task) MHA: merging distinct KV heads is
        // what pays off there, so allow cross-group fusion even for group == 1.
        // Must match host tiling / AICPU metadata exactly (task count contract).
        const bool tinyKvFusion = faiTilingData->maxKvSeqlen <= kvBaseTile;
        fa950_task::Shape taskShape{};
        if (taskBegin < taskEnd) {
            taskShape = GetBatchTaskShape<FusedGroups>(*faiTilingData, static_cast<uint32_t>(qSeqlen), qHeads, kvHeads,
                                                       qBaseTile, batchCount, coreNum, tinyKvFusion,
                                                       flashDecodeFlag == 0U);
        }
        // Cross-task pipelining state
        uint32_t tileIssued = 0U;
        uint32_t pvIssued = 0U;
        uint32_t taskSeq = 0U;
#ifdef __DAV_CUBE__
        uint32_t pvPBufId = 0U;
#endif
#ifdef __DAV_VEC__
        uint32_t tilePBufId = 0U;
        uint32_t pvTileMod = 0U;
#endif
        PvTaskDesc pvTasks[PV_DESC_SLOTS];
        PvTileDesc pvTiles[PV_DESC_SLOTS];
        // L0 A/B stage counters in exact issue order
        uint64_t l0AStagesIssued = 0U;
        uint64_t l0BStagesIssued = 0U;
        for (uint32_t taskIdx = taskBegin; taskIdx < taskEnd; taskIdx += taskStep) {
            while (taskIdx >= curTotalTaskNum) {
                ++curBatch;
                preTotalTaskNum = curTotalTaskNum;
                const int64_t previousQSeqlen = qSeqlen;
                qSeqlen = GetQSeqLen(curBatch, faiTilingData->maxQSeqlen, gActualQseqlen, gSeqUsedQ);
                if (qSeqlen != previousQSeqlen) {
                    taskShape = GetBatchTaskShape<FusedGroups>(*faiTilingData, static_cast<uint32_t>(qSeqlen), qHeads,
                                                               kvHeads, qBaseTile, batchCount, coreNum, tinyKvFusion,
                                                               flashDecodeFlag == 0U);
                }
                curTotalTaskNum += taskShape.totalTasks;
            }
            if (curBatch != cachedBatch) {
                // Compute all batch base offsets directly in O(1) once per batch
                // instead of accumulating per-step physical strides inside while.
                if constexpr (qFormat == Format::BNSD) {
                    qBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(qHeads) * qHeadStride;
                    oBOffset =
                        static_cast<int64_t>(curBatch) * static_cast<int64_t>(faiTilingData->maxQSeqlen) * strideO;
                } else if constexpr (qFormat == Format::TND) {
                    qTokStart = static_cast<int64_t>(gActualQseqlen.GetValue(curBatch));
                    qBOffset = qTokStart * strideQ;
                    oBOffset = qTokStart * strideO;
                } else {
                    qTokStart = static_cast<int64_t>(curBatch) * static_cast<int64_t>(faiTilingData->maxQSeqlen);
                    qBOffset = qTokStart * strideQ;
                    oBOffset = qTokStart * strideO;
                }
                if constexpr (kvcacheType == CacheMode::normalCache) {
                    if constexpr (kvFormat == Format::BNSD) {
                        kBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(kvHeads) * kvHeadStrideK;
                        vBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(kvHeads) * kvHeadStrideV;
                    } else if constexpr (kvFormat == Format::TND) {
                        const int64_t kvTokStart = static_cast<int64_t>(gActualKvseqlen.GetValue(curBatch));
                        kBOffset = kvTokStart * strideK;
                        vBOffset = kvTokStart * strideV;
                    } else {
                        const int64_t kvTokStart = static_cast<int64_t>(curBatch) * params.kvSeqlenAllocated;
                        kBOffset = kvTokStart * strideK;
                        vBOffset = kvTokStart * strideV;
                    }
                } else {
                    blockBOffset = static_cast<int64_t>(curBatch) * static_cast<int64_t>(maxNumBlocksPerBatch);
                }
                kvSeqlen = GetKvSeqLen(curBatch, gActualKvseqlen, gSeqUsedKv);
                cachedBatch = curBatch;
            }
            uint32_t taskIdxCurBatch = taskIdx - preTotalTaskNum;
            uint32_t kvHeadIdx;
            uint32_t qNStartIdx;
            uint32_t qNBlockSize;
            uint32_t qRowStart;
            uint32_t qRowsInTask;
            if (AllowFD && flashDecodeFlag != 0U) {
                // FD base blocks are enumerated by the classic host schedule.
                uint32_t curQNBlockTile =
                    GetQNBlockTile(static_cast<uint32_t>(qSeqlen), groupSize, qBaseTile < Q_M_TILE_MAX);
                uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
                uint32_t qNTaskNum = qNBlockNumPerGroup * kvHeads;
                const uint32_t qSTileIdx = taskIdxCurBatch / qNTaskNum;
                uint32_t qNBlockIdx = taskIdxCurBatch - qSTileIdx * qNTaskNum;
                kvHeadIdx = qNBlockIdx / qNBlockNumPerGroup;
                uint32_t qNBlockIdxInGroup = qNBlockIdx - kvHeadIdx * qNBlockNumPerGroup;
                qNStartIdx = kvHeadIdx * groupSize + qNBlockIdxInGroup * curQNBlockTile;
                qNBlockSize = AscendC::Std::min(curQNBlockTile, groupSize - qNBlockIdxInGroup * curQNBlockTile);
                qRowStart = qSTileIdx * qBaseTile;
                qRowsInTask = qSeqlen - qRowStart > qBaseTile ? qBaseTile : qSeqlen - qRowStart;
            } else {
                const fa950_task::Task geometry = fa950_task::Decode(
                    taskShape, taskIdxCurBatch, static_cast<uint32_t>(qSeqlen), qHeads, kvHeads, qBaseTile);
                kvHeadIdx = groupIsPow2 ? geometry.headStart >> groupShift : geometry.headStart / groupSize;
                qNStartIdx = geometry.headStart;
                qNBlockSize = geometry.heads;
                qRowStart = geometry.qStart;
                qRowsInTask = geometry.qRows;
            }
            int64_t gmOffsetQ = 0;
            int64_t gmOffsetK = 0;
            int64_t gmOffsetV = 0;
            int64_t gmOffsetO = 0;
            const int64_t qSOffset = qRowStart;
            gmOffsetQ = qBOffset + qSOffset * strideQ + qNStartIdx * qHeadStride;
            uint32_t qSBlockSize = qRowsInTask;
            // Tasks spanning several KV heads are executed as serial segments
            // that reuse the same L1 Q tile and accumulate into the same rows.
            uint32_t segmentCount = 1U;
            uint32_t segmentHeads = qNBlockSize;
            if constexpr (FusedGroups) {
                if (qNBlockSize > groupSize) {
                    segmentCount = groupIsPow2 ? qNBlockSize >> groupShift : qNBlockSize / groupSize;
                    segmentHeads = qNBlockSize / segmentCount;
                }
            }
            const uint32_t segmentRows = qSBlockSize * segmentHeads;
            uint32_t rowNum = qSBlockSize * qNBlockSize;
#ifdef __DAV_CUBE__
            // Issue Q GM->L1 MTE2 as early as possible so its HBM latency overlaps
            // with K/V/O/LSE offsets, SWA/causal window bounds, and PvTaskDesc setup.
            uint32_t qShapeCol = strideQ;
            auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(qBaseTile, qShapeCol);
            auto gmQLayoutTlaDN = tla::MakeLayout<ElementQ, LayoutQ>(qShapeCol, qBaseTile);
            auto gmQTensorTla = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
            auto gmQTensorTlaDN = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTlaDN, Arch::PositionGM{});
            GemmCoord actualBlockShapeQ{rowNum, embed, 0};
            if constexpr (IsDN) {
                blockMmadQK.loadQGM(gmQTensorTlaDN, actualBlockShapeQ, qSBlockSize, qNBlockSize, qHeadStride);
            } else if (segmentCount == 1U) {
                blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ, qSBlockSize, qNBlockSize, qHeadStride);
            } else {
                // One Q tile per KV head; each segment owns a 16-row padded
                // slice so the fused QK reads stay segment-local.
                for (uint32_t seg = 0U; seg < segmentCount; ++seg) {
                    auto gmSegmentQ = tla::MakeTensor(gQ[gmOffsetQ + seg * segmentHeads * qHeadStride], gmQLayoutTla,
                                                      Arch::PositionGM{});
                    GemmCoord segmentShape{segmentRows, embed, 0};
                    blockMmadQK.loadQGM(gmSegmentQ, segmentShape, qSBlockSize, segmentHeads, qHeadStride,
                                        seg * RoundUp(segmentRows, 16U) * RoundUp(embed, 16U), seg == 0U,
                                        seg + 1U == segmentCount);
                }
            }
#endif
#ifdef __DAV_VEC__
            gmOffsetO = oBOffset + qSOffset * strideO + qNStartIdx * oHeadStride;
            uint32_t lseHeadStride = 0U;
            uint64_t lseOffset = 0U;
            if constexpr (LseMode || AllowFD) {
                if constexpr (qFormat == Format::TND) {
                    lseHeadStride = static_cast<uint32_t>(params.storage.totalQTokens);
                    lseOffset = static_cast<uint64_t>(qNStartIdx) * lseHeadStride +
                                static_cast<uint64_t>(qTokStart + qSOffset);
                } else {
                    lseHeadStride = static_cast<uint32_t>(faiTilingData->maxQSeqlen);
                    const uint64_t batchTokenStart = qFormat == Format::BNSD
                                                        ? static_cast<uint64_t>(curBatch) * lseHeadStride
                                                        : static_cast<uint64_t>(qTokStart);
                    lseOffset = batchTokenStart * qHeads + static_cast<uint64_t>(qNStartIdx) * lseHeadStride + qSOffset;
                }
            }
#endif
            int64_t kvSOffset = 0;
            int64_t kHeadStrideL1 = 0;
            int64_t vHeadStrideL1 = 0;
            if constexpr (kvcacheType == CacheMode::pagedCache && kvcacheShape == PageShape::BnNBsD) {
                strideK = embed;
                strideV = embedV;
                gmOffsetK = static_cast<uint64_t>(kvHeadIdx) * embed * blockSize;
                gmOffsetV = static_cast<uint64_t>(kvHeadIdx) * embedV * blockSize;
                kHeadStrideL1 = static_cast<int64_t>(embed) * blockSize;
                vHeadStrideL1 = static_cast<int64_t>(embedV) * blockSize;
            } else if (cacheLayout == CacheLayout::nd) {
                gmOffsetK = kBOffset + static_cast<uint64_t>(kvHeadIdx) * kvHeadStrideK;
                gmOffsetV = vBOffset + static_cast<uint64_t>(kvHeadIdx) * kvHeadStrideV;
                kHeadStrideL1 = kvHeadStrideK;
                vHeadStrideL1 = kvHeadStrideV;
            } else {
                gmOffsetK = kBOffset + static_cast<uint64_t>(kvHeadIdx * embed) * kvNumTokens;
                gmOffsetV = vBOffset + static_cast<uint64_t>(kvHeadIdx * embedV) * kvNumTokens;
                kHeadStrideL1 = static_cast<int64_t>(embed) * kvNumTokens;
                vHeadStrideL1 = static_cast<int64_t>(embedV) * kvNumTokens;
            }
            const int64_t vHeadStride = vHeadStrideL1;
            // P is written back per KV head so each segment starts on a 16-row
            // L1 boundary; single-segment tasks keep the contiguous fast path.
#ifdef __DAV_VEC__
            epilogueOnlineSoftmax.SetSegmentRows(segmentCount > 1U ? segmentRows : 0U);
#endif
            uint32_t rowNumRound = 0;
            if constexpr (IsDN) {
                rowNumRound = RoundUp(rowNum, 32U);
            } else {
                rowNumRound = RoundUp(rowNum, 16U);
            }
            uint32_t qkRowNumRound = rowNumRound;
            uint32_t kvSTileSizeAct = kvBaseTile;

            uint32_t kvStart = 0;
            uint32_t noSkipKvS = static_cast<uint32_t>(kvSeqlen);
            int64_t windowSizeLeftStartLen = 0;
            int64_t windowSizeLeftEndLen = 0;
            int64_t windowSizeRightStartLen = 0;
            int64_t windowSizeRightEndLen = 0;
            bool notPreMask = true;
            bool notNextMask = true;
            int32_t delStartRow = 0;
            int32_t delEndRow = static_cast<int32_t>(qSeqlen);
            const int32_t qSTileStart = static_cast<int32_t>(qRowStart);
            if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                int64_t causalKvEnd;
                if (d512) {
                    // Bottom-right aligned center of the tile's last row; use
                    // the actual tile rows so tail tiles do not over-extend.
                    causalKvEnd = qSOffset + qSBlockSize + kvSeqlen - qSeqlen;
                } else {
                    causalKvEnd = qSOffset + qBaseTile + kvSeqlen - qSeqlen;
                }
                if (causalKvEnd < 0) {
                    causalKvEnd = 0;
                }
                noSkipKvS = AscendC::Std::min((uint32_t)kvSeqlen, (uint32_t)causalKvEnd);
            } else if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                // Use the actual ragged lengths and signed bounds before clipping.
                // Negative windows are unlimited; Q and K have different bounds.
                const int64_t qLength = static_cast<int64_t>(qSeqlen);
                const int64_t kvLength = static_cast<int64_t>(kvSeqlen);
                const int64_t seqDiff = kvLength - qLength;
                const int64_t qBlockBase = qSOffset;
                notPreMask = windowSizeLeft < 0 || windowSizeLeft >= kvLength - 1;
                notNextMask = windowSizeRight < 0 || windowSizeRight >= qLength - 1;
                if (!notPreMask) {
                    const int64_t leftOrigin = seqDiff - windowSizeLeft;
                    windowSizeLeftStartLen = qBlockBase + leftOrigin;
                    windowSizeLeftEndLen = windowSizeLeftStartLen + qSBlockSize;
                    const int64_t firstKey =
                        AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeLeftStartLen));
                    const uint32_t firstToken = static_cast<uint32_t>(firstKey);
                    kvStart = kvTileIsPow2 ? firstToken >> kvTileShift : firstToken / kvBaseTile;
                    if (windowSizeLeftEndLen > kvLength) {
                        delStartRow = static_cast<int32_t>(
                            AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, kvLength - leftOrigin)));
                    }
                }
                if (!notNextMask) {
                    const int64_t rightOrigin = seqDiff + windowSizeRight;
                    windowSizeRightStartLen = qBlockBase + rightOrigin;
                    // Exclusive upper bound for the last Q row in this tile.
                    windowSizeRightEndLen = windowSizeRightStartLen + qSBlockSize;
                    const int64_t endKey =
                        AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeRightEndLen));
                    noSkipKvS = static_cast<uint32_t>(endKey);
                    if (windowSizeRightStartLen < 0) {
                        delEndRow = static_cast<int32_t>(
                            AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, -rightOrigin)));
                    }
                }
            }
            const uint64_t paddedKv = static_cast<uint64_t>(noSkipKvS) + kvBaseTile - 1U;
            const uint32_t kvSLoopNum = static_cast<uint32_t>(
                kvTileIsPow2 ? paddedKv >> kvTileShift : paddedKv / kvBaseTile);

            uint32_t fullyMaskedRowsPerHead = 0;
            if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                fullyMaskedRowsPerHead = noSkipKvS < qSBlockSize ? qSBlockSize - noSkipKvS : 0;
            }

            bool emptySpan = (kvSLoopNum == 0);
            if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                emptySpan = emptySpan || (kvStart >= kvSLoopNum);
            }
            // An empty span still has to retire the PV/rescale work left pending by
            // earlier tasks: initOutputs reuses the same epilogue UB, L1 P and O-tmp
            // stages. Such a task runs only the drain iterations of the loop below
            // and initializes its O/LSE afterwards.
            uint32_t kvSplitStart = 0U;
            uint32_t kvSplitEnd = 0U;
            bool writePartial = false;
            uint32_t partialId = 0U;
            if (!emptySpan) {
                kvSplitStart = kvStart;
                kvSplitEnd = kvSLoopNum;
                if (AllowFD && flashDecodeFlag != 0U) {
                    if (taskIdx == static_cast<uint32_t>(fdBaseTaskStart)) {
                        kvSplitStart = static_cast<uint32_t>(fdFirstKvTileStart);
                    }
                    if (taskIdx + 1U == static_cast<uint32_t>(fdBaseTaskEnd)) {
                        kvSplitEnd = static_cast<uint32_t>(fdLastKvTileEnd);
                    }
                    kvSplitEnd = AscendC::Std::min(kvSplitEnd, kvSLoopNum);
                    kvSplitStart = AscendC::Std::min(kvSplitStart, kvSplitEnd);
                    for (uint32_t combineIdx = 0; combineIdx < fdCombineTaskNum; ++combineIdx) {
                        const int32_t combineBaseTask = faiTilingData->fdCombineSchedules[combineIdx].baseTask;
                        if (combineBaseTask == static_cast<int32_t>(taskIdx)) {
                            writePartial = true;
                            partialId =
                                static_cast<uint32_t>(faiTilingData->fdCombineSchedules[combineIdx].partialStart +
                                                      static_cast<int32_t>(coreIdx) -
                                                      faiTilingData->fdCombineSchedules[combineIdx].firstCore);
                            break;
                        }
                    }
                }
            }
            const uint32_t kvSLoopCount = kvSplitEnd - kvSplitStart;
#ifdef __DAV_CUBE__
            if (kvSLoopCount == 0U) {
                // Q load was hoisted before kvSLoopCount; release MTE1->MTE2 EVENT_ID0
                // so subsequent tasks or ReleaseSyncFlags never stall.
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            }
            if constexpr (standardPaged) {
                if (sharePage && kvSLoopCount != 0U) {
                    const uint32_t firstPage = (kvSplitStart * kvBaseTile) >> pageShift;
                    const __gm__ int32_t* firstEntry =
                        reinterpret_cast<const __gm__ int32_t*>(params.blockTables) + blockBOffset + firstPage;
                    const uintptr_t line = reinterpret_cast<uintptr_t>(firstEntry) & ~uintptr_t{63U};
                    AscendC::GlobalTensor<uint64_t> pageTableLine;
                    pageTableLine.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(line));
                    AscendC::DataCachePreload(pageTableLine, int16_t{0});
                }
            }
            uint32_t kShapeCol = strideK;
            uint32_t vShapeCol = strideV;
            uint32_t kShapeRow = 0;
            if constexpr (kvcacheType == CacheMode::pagedCache) {
                kShapeRow = numBlocks * blockSize;
            } else {
                kShapeRow = kvSeqlen;
            }
            auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(kShapeCol, kShapeRow);
            auto gmKLayoutTlaDN = tla::MakeLayout<ElementK, LayoutK>(kShapeRow, kShapeCol);
            auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetK], gmKLayoutTla, Arch::PositionGM{});
            auto gmKTensorTlaDN = tla::MakeTensor(gK[gmOffsetK], gmKLayoutTlaDN, Arch::PositionGM{});
#endif
            const uint32_t taskStatsSlot = taskSeq % fa950_plan::STATS_TASK_STAGES;
            const uint32_t taskDescSlot = taskSeq % PV_DESC_SLOTS;
            if (kvSLoopCount != 0U) {
                PvTaskDesc& pvTask = pvTasks[taskDescSlot];
#ifdef __DAV_CUBE__
                pvTask.gmOffsetV = static_cast<uint64_t>(gmOffsetV);
                pvTask.blockBOffset = static_cast<uint64_t>(blockBOffset);
                pvTask.kShapeRow = kShapeRow;
                pvTask.vShapeCol = vShapeCol;
                pvTask.kvNumTokens = kvNumTokens;
                pvTask.rowNum = rowNum;
                pvTask.rowNumRound = rowNumRound;
                if constexpr (FusedGroups) {
                    pvTask.segmentRows = segmentRows;
                    pvTask.segmentCount = segmentCount;
                    pvTask.vHeadStride = vHeadStride;
                }
#endif
#ifdef __DAV_VEC__
                pvTask.gmOffsetO = static_cast<uint64_t>(gmOffsetO);
                pvTask.lseOffset = lseOffset;
                pvTask.strideO = static_cast<uint32_t>(strideO);
                pvTask.oHeadStride = static_cast<uint32_t>(oHeadStride);
                pvTask.lseHeadStride = lseHeadStride;
                pvTask.rowNum = rowNum;
                pvTask.kvSLoopCount = kvSLoopCount;
                pvTask.qSBlockSize = qSBlockSize;
                pvTask.qNBlockSize = qNBlockSize;
                pvTask.statsSlot = taskStatsSlot;
                if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                    pvTask.fullyMaskedRowsPerHead = fullyMaskedRowsPerHead;
                } else {
                    pvTask.fullyMaskedRowsPerHead = 0U;
                }
                if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                    pvTask.delStartRow = delStartRow;
                    pvTask.delEndRow = delEndRow;
                    pvTask.qSeqlen = static_cast<uint32_t>(qSeqlen);
                    pvTask.qSTileStart = static_cast<uint32_t>(qSTileStart);
                }
                pvTask.partialId = partialId;
                pvTask.writePartial = writePartial;
#endif
            }
            // Only the last task flushes the delayed PV queue
            const bool lastTaskOnCore = (taskIdx + taskStep >= taskEnd);
            const bool flushPvQueue = lastTaskOnCore || emptySpan;
            const uint32_t kvLoopEnd = kvSLoopCount + (flushPvQueue ? PV_DESC_SLOTS : 0U);
            for (uint32_t kvSTileRelIdx = 0; kvSTileRelIdx < kvLoopEnd; ++kvSTileRelIdx) {
                const bool inDrain = (kvSTileRelIdx >= kvSLoopCount);
                const uint32_t pipelineTileSeq = tileIssued;
                if (!inDrain) {
                    const uint32_t kvSTileIdx = kvSplitStart + kvSTileRelIdx;
                    if (kvSTileIdx == kvSLoopNum - 1) {
                        kvSTileSizeAct = noSkipKvS - kvSTileIdx * kvBaseTile;
                    } else {
                        kvSTileSizeAct = kvBaseTile;
                    }
                    GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed};
                    uint32_t ubSBufId = pipelineTileSeq & (UB_S_OTMP_BUF_STAGES - 1U);
                    int64_t stride = 64;
                    uint32_t qkReadyFlagId = ubSBufId;
                    Arch::CrossCoreFlag qkReadyFlag(qkReadyFlagId);
                    // Only per-tile fields are recorded inside the KV loop.
                    PvTileDesc& pvTile = pvTiles[tileIssued % PV_DESC_SLOTS];
                    pvTile.kvSTileSizeAct = kvSTileSizeAct;
#ifdef __DAV_CUBE__
                    pvTile.kvSTileIdx = kvSTileIdx;
                    int32_t physicalPage = -1;
                    uint32_t pageOffset = 0U;
                    if constexpr (standardPaged) {
                        if (sharePage) {
                            const uint32_t tokenOffset = kvSTileIdx * kvBaseTile;
                            physicalPage = gBlockTable.GetValue(blockBOffset + (tokenOffset >> pageShift));
                            pageOffset = tokenOffset & pageMask;
                        }
                    }
                    pvTile.physicalPage = physicalPage;
                    pvTile.pageOffset = static_cast<uint16_t>(pageOffset);
#endif
#ifdef __DAV_VEC__
                    pvTile.relIdx = kvSTileRelIdx;
#endif
                    pvTile.taskSlot = taskDescSlot;
#ifdef __DAV_CUBE__
                    auto ubSCur =
                        resource.ubBuf.template GetBufferByByte<ElementS>(ubPlan.s + ubPlan.sBytes * ubSBufId);
                    auto ubSLayoutTla =
                        tla::MakeLayout<ElementS, LayoutS>(qkRowNumRound, RoundUp(kvSTileSizeAct, ubSRoundTile));
                    auto ubSLayoutTlaDN = tla::MakeLayout<ElementS, LayoutS>(RoundUp(kvSTileSizeAct, 16), 64);
                    auto ubSTensorTla = tla::MakeTensor(ubSCur, ubSLayoutTla, Arch::PositionUB{});
                    auto ubSTensorTlaDN = tla::MakeTensor(ubSCur, ubSLayoutTlaDN, Arch::PositionUB{});
                    uint64_t prefixSumL0AStages = l0AStagesIssued;
                    uint64_t prefixSumL0BStages = l0BStagesIssued;
                    if constexpr (IsDN) {
                        blockMmadQK(gmKTensorTlaDN, ubSTensorTlaDN, gBlockTable[blockBOffset], actualBlockShapeQK,
                                    blockSize, kvSTileIdx, pipelineTileSeq, 0, kvHeads, kvNumTokens, kvBaseTile, 0,
                                    0, 0, qSBlockSize, qNBlockSize, qkReadyFlag, prefixSumL0AStages,
                                    prefixSumL0BStages, physicalPage, pageOffset);
                    } else {
                        for (uint32_t seg = 0U; seg < segmentCount; ++seg) {
                            GemmCoord segmentShape{segmentRows, kvSTileSizeAct, embed};
                            if (segmentCount == 1U) {
                                blockMmadQK(gmKTensorTla, ubSTensorTla, gBlockTable[blockBOffset], segmentShape,
                                            blockSize, kvSTileIdx, pipelineTileSeq, 0, kvHeads, kvNumTokens,
                                            kvBaseTile, 0, 0, 0, qSBlockSize, qNBlockSize, qkReadyFlag,
                                            prefixSumL0AStages, prefixSumL0BStages, physicalPage, pageOffset);
                            } else {
                                auto gmSegmentK = tla::MakeTensor(gK[gmOffsetK + seg * kHeadStrideL1], gmKLayoutTla,
                                                                  Arch::PositionGM{});
                                blockMmadQK(gmSegmentK, ubSTensorTla, gBlockTable[blockBOffset], segmentShape,
                                            blockSize, kvSTileIdx, pipelineTileSeq, 0, kvHeads, kvNumTokens,
                                            kvBaseTile, 0, 0, 0, qSBlockSize, segmentHeads, qkReadyFlag,
                                            prefixSumL0AStages + seg * qkL0ATotalStages,
                                            prefixSumL0BStages + seg * qkL0BTotalStages, physicalPage, pageOffset,
                                            seg * RoundUp(segmentRows, 16U) * RoundUp(embed, 16U), seg * segmentRows,
                                            rowNum, seg == 0U, seg + 1U == segmentCount);
                            }
                        }
                    }
                    if (kvSTileRelIdx == kvSLoopCount - 1U) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
                    l0AStagesIssued += qkL0ATotalStages * segmentCount;
                    l0BStagesIssued += qkL0BTotalStages * segmentCount;
#endif
#ifdef __DAV_VEC__
                    const uint32_t l1PBufId = tilePBufId;
                    uint32_t softmaxReadyFlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag softmaxReadyFlag(softmaxReadyFlagId);
                    auto l1PCur =
                        resource.l1Buf.template GetBufferByByte<ElementP>(pvL1AddrStart_ + pvL1StrideBytes * l1PBufId);
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, Catlass::layout::zN>(rowNum, kvSTileSizeAct);
                    auto l1PTensorTla = tla::MakeTensor(l1PCur, l1PLayoutTla, Arch::PositionL1{});
                    // Task n's final lse rescale may still read the other slot.
                    epilogueOnlineSoftmax.SetStatsSlot(taskStatsSlot);
                    if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                        if (d512) {
                            // Positional causal mask: center of the tile's
                            // first logical row, bottom-right aligned with the
                            // effective Q/KV lengths.
                            int32_t qTileCenterStart = static_cast<int32_t>(qSTileStart + kvSeqlen - qSeqlen);
                            uint32_t kvSStartIdx = kvSTileIdx * kvBaseTile;
                            uint32_t kvSEndIdx = kvSStartIdx + kvSTileSizeAct;
                            bool doTriUMask = qTileCenterStart < static_cast<int32_t>(kvSEndIdx - 1);
                            if (doTriUMask) {
                                epilogueOnlineSoftmax.template operator()<false>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag, qTileCenterStart, kvSStartIdx, qSBlockSize,
                                    qNBlockSize);
                            } else {
                                epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                      l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize,
                                                      qNBlockSize);
                            }
                        } else {
                            auto gmMaskLayoutTla = tla::MakeLayout<ElementMask, LayoutMask>(2048, 2048);
                            auto gmMaskTensorTla = tla::MakeTensor(gMask, gmMaskLayoutTla, Arch::PositionGM{});
                            int64_t triUp = static_cast<int64_t>(noSkipKvS) - qSBlockSize;
                            uint32_t triDown = noSkipKvS;
                            uint32_t kvSStartIdx = kvSTileIdx * kvBaseTile;
                            uint32_t kvSEndIdx = kvSStartIdx + kvSTileSizeAct;
                            bool doTriUMask = triUp < static_cast<int64_t>(kvSEndIdx - 1);
                            if (doTriUMask) {
                                epilogueOnlineSoftmax(l1PTensorTla, gmMaskTensorTla, actualBlockShapeQK,
                                                      (kvSTileRelIdx == 0), ubSBufId, l1PBufId, qkReadyFlag,
                                                      softmaxReadyFlag, triUp, triDown, 0u, 0u, kvSStartIdx, kvSEndIdx,
                                                      1, qSBlockSize, qNBlockSize);
                            } else {
                                epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                      l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize,
                                                      qNBlockSize);
                            }
                        }
                    } else if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                        int64_t kvSStartIdxI = static_cast<int64_t>(kvSTileIdx) * kvBaseTile;
                        int64_t kvSEndIdxI = kvSStartIdxI + kvSTileSizeAct;
                        // Boundary intervals are half-open. Skip a mask when even the most
                        // restrictive row on that side admits every key in the tile.
                        const bool doTriUPreMask = !notPreMask && windowSizeLeftStartLen < kvSEndIdxI &&
                                                   windowSizeLeftEndLen > kvSStartIdxI + 1;
                        const bool doTriUNextMask = !notNextMask && windowSizeRightStartLen < kvSEndIdxI - 1 &&
                                                    windowSizeRightEndLen > kvSStartIdxI;
                        if (d512) {
                            if (doTriUPreMask || doTriUNextMask) {
                                // Window bounds are clamped to the effective
                                // lengths (Sk-1 / Sq-1), matching the donor;
                                // on effective positions this clamp behaves
                                // like an unlimited window because no token
                                // outside [0, Sk-1] is ever visited.
                                const int32_t left = static_cast<int32_t>(
                                    windowSizeLeft < 0
                                        ? kvSeqlen - 1
                                        : AscendC::Std::min(windowSizeLeft, static_cast<int64_t>(kvSeqlen - 1)));
                                const int32_t right = static_cast<int32_t>(
                                    windowSizeRight < 0
                                        ? qSeqlen - 1
                                        : AscendC::Std::min(windowSizeRight, static_cast<int64_t>(qSeqlen - 1)));
                                epilogueOnlineSoftmax.template operator()<true>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag,
                                    static_cast<int32_t>(qSTileStart + kvSeqlen - qSeqlen),
                                    static_cast<uint32_t>(kvSStartIdxI), qSBlockSize, qNBlockSize, left, right);
                            } else {
                                epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                      l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize,
                                                      qNBlockSize);
                            }
                        } else {
                            auto gmMaskLayoutTla = tla::MakeLayout<ElementMask, LayoutMask>(2048, 2048);
                            auto gmMaskTensorTla = tla::MakeTensor(gMask, gmMaskLayoutTla, Arch::PositionGM{});
                            if (doTriUPreMask || doTriUNextMask) {
                                epilogueOnlineSoftmax(
                                    l1PTensorTla, gmMaskTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                    l1PBufId, qkReadyFlag, softmaxReadyFlag, kvSStartIdxI, doTriUPreMask,
                                    doTriUNextMask, windowSizeLeftStartLen, windowSizeLeftEndLen,
                                    windowSizeRightStartLen, windowSizeRightEndLen, qSBlockSize, qNBlockSize, 1u);
                            } else {
                                epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                      l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize,
                                                      qNBlockSize);
                            }
                        }
                    } else {
                        if constexpr (IsDN) {
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                  l1PBufId, qkReadyFlag, softmaxReadyFlag, 1, qSBlockSize, qNBlockSize);
                        } else {
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                  l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize, qNBlockSize);
                        }
                    }
                    tilePBufId = tilePBufId + 1U == pL1BufNum ? 0U : tilePBufId + 1U;
#endif
                    ++tileIssued;
                }
                if (pvIssued < tileIssued && (inDrain || pvIssued + PRE_LAUNCH < tileIssued)) {
                    // Tile issued PRE_LAUNCH tiles ago (maybe by the previous task).
                    const PvTileDesc& pvTile = pvTiles[pvIssued % PV_DESC_SLOTS];
                    const PvTaskDesc& pvTask = pvTasks[pvTile.taskSlot];
                    const uint32_t pipelineTileSeqNow = pvIssued;
                    GemmCoord actualBlockShapePV{pvTask.rowNum, embedV, pvTile.kvSTileSizeAct};
                    uint32_t ubOTmpBufId = otmpStages_ == 2U ? pipelineTileSeqNow & 1U : 0U;
                    uint32_t pvReadyFlagId = ubOTmpBufId + UB_S_OTMP_BUF_STAGES + pL1BufNum;
#ifdef __DAV_CUBE__
                    const uint32_t l1PBufId = pvPBufId;
                    // D512 LO holds one 128-column piece; use the delayed tile's rows.
                    auto ubOTmpCur =
                        resource.ubBuf.template GetBufferByByte<ElementOTmp>(ubPlan.lo + ubPlan.loBytes * ubOTmpBufId);
                    auto ubOTmpLayoutTla =
                        tla::MakeLayout<ElementOTmp, LayoutOTmp>(pvTask.rowNumRound, d512 ? 128U : embedVRound);
                    auto ubOTmpTensorTla = tla::MakeTensor(ubOTmpCur, ubOTmpLayoutTla, Arch::PositionUB{});
                    uint32_t softmaxReadyFlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag softmaxReadyFlag(softmaxReadyFlagId);
                    Arch::CrossCoreFlag pvReadyFlag(pvReadyFlagId);
                    auto gmVLayoutTlaNow = tla::MakeLayout<ElementV, LayoutV>(pvTask.kShapeRow, pvTask.vShapeCol);
                    auto gmVTensorTlaNow = tla::MakeTensor(gV[pvTask.gmOffsetV], gmVLayoutTlaNow, Arch::PositionGM{});
                    if constexpr (!FusedGroups) {
                        blockMmadPV(gmVTensorTlaNow, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset],
                                    actualBlockShapePV, blockSize, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads,
                                    pvTask.kvNumTokens, kvBaseTile, 0, 0, 0, softmaxReadyFlag, pvReadyFlag,
                                    l0AStagesIssued, l0BStagesIssued, l1PBufId, pvTile.physicalPage, pvTile.pageOffset,
                                    d512);
                        l0AStagesIssued += pvL0ATotalStages;
                        l0BStagesIssued += pvL0BTotalStages;
                    } else if (pvTask.segmentCount == 1U) {
                        blockMmadPV(gmVTensorTlaNow, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset],
                                    actualBlockShapePV, blockSize, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads,
                                    pvTask.kvNumTokens, kvBaseTile, 0, 0, 0, softmaxReadyFlag, pvReadyFlag,
                                    l0AStagesIssued, l0BStagesIssued, l1PBufId, pvTile.physicalPage, pvTile.pageOffset,
                                    d512);
                        l0AStagesIssued += pvL0ATotalStages;
                        l0BStagesIssued += pvL0BTotalStages;
                    } else if (d512) {
                        // LO holds only 128 columns. Complete all KV-head segments
                        // for a piece before waking AIV, then reuse LO for the next
                        // piece; segment-major delivery would overwrite unread rows.
                        for (uint32_t piece = 0U; piece < 4U; ++piece) {
                            for (uint32_t seg = 0U; seg < pvTask.segmentCount; ++seg) {
                                auto gmSegmentV =
                                    tla::MakeTensor(gV[pvTask.gmOffsetV + seg * pvTask.vHeadStride + piece * 128U],
                                                    gmVLayoutTlaNow, Arch::PositionGM{});
                                GemmCoord segmentShape{pvTask.segmentRows, 128U, pvTile.kvSTileSizeAct};
                                blockMmadPV(
                                    gmSegmentV, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], segmentShape,
                                    blockSize, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads, pvTask.kvNumTokens,
                                    kvBaseTile, 0, 0, 0, softmaxReadyFlag, pvReadyFlag, l0AStagesIssued,
                                    l0BStagesIssued, l1PBufId, pvTile.physicalPage, pvTile.pageOffset, true,
                                    seg * RoundUp(pvTask.segmentRows, 16U) * RoundUp(pvTile.kvSTileSizeAct, 16U),
                                    seg * pvTask.segmentRows, pvTask.rowNum, seg == 0U, seg + 1U == pvTask.segmentCount,
                                    seg, pvTask.segmentCount, piece == 0U, piece == 3U);
                                l0AStagesIssued += pvL0ATotalStages;
                                l0BStagesIssued += pvL0BTotalStages;
                            }
                        }
                    } else {
                        // One PV per KV head: each segment starts a new 16-row
                        // slice of the P tile and lands on its own O rows.
                        for (uint32_t seg = 0U; seg < pvTask.segmentCount; ++seg) {
                            auto gmSegmentV = tla::MakeTensor(gV[pvTask.gmOffsetV + seg * pvTask.vHeadStride],
                                                              gmVLayoutTlaNow, Arch::PositionGM{});
                            GemmCoord segmentShape{pvTask.segmentRows, embedV, pvTile.kvSTileSizeAct};
                            blockMmadPV(gmSegmentV, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], segmentShape,
                                        blockSize, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads,
                                        pvTask.kvNumTokens, kvBaseTile, 0, 0, 0, softmaxReadyFlag, pvReadyFlag,
                                        l0AStagesIssued, l0BStagesIssued, l1PBufId, pvTile.physicalPage,
                                        pvTile.pageOffset, false,
                                        seg * RoundUp(pvTask.segmentRows, 16U) * RoundUp(pvTile.kvSTileSizeAct, 16U),
                                        seg * pvTask.segmentRows, pvTask.rowNum, seg == 0U,
                                        seg + 1U == pvTask.segmentCount, seg, pvTask.segmentCount);
                            l0AStagesIssued += pvL0ATotalStages;
                            l0BStagesIssued += pvL0BTotalStages;
                        }
                    }
                    pvPBufId = pvPBufId + 1U == pL1BufNum ? 0U : pvPBufId + 1U;
#endif
#ifdef __DAV_VEC__
                    const uint32_t kvSTileRelIdxNow = pvTile.relIdx;
                    Arch::CrossCoreFlag pvReadyFlag(pvReadyFlagId);
                    const uint32_t curTileMod = pvTileMod;
                    // Read the statistics slot of the task that owns this tile.
                    epilogueRescaleO.SetStatsSlot(pvTask.statsSlot);
                    uint32_t fmRowsPerHead = pvTask.fullyMaskedRowsPerHead;
                    int32_t swaDelStartRow = 0;
                    int32_t swaDelEndRow = 0;
                    uint32_t swaQSeqlen = 0;
                    uint32_t swaQSTileStart = 0;
                    if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                        fmRowsPerHead = 0U;
                        swaDelStartRow = pvTask.delStartRow;
                        swaDelEndRow = pvTask.delEndRow;
                        swaQSeqlen = pvTask.qSeqlen;
                        swaQSTileStart = pvTask.qSTileStart;
                    }
                    auto gmOLayoutTlaNow = tla::MakeLayout<ElementO, LayoutO>(qBaseTile, pvTask.strideO);
                    auto gmOTensorTlaNow = tla::MakeTensor(gO[pvTask.gmOffsetO], gmOLayoutTlaNow, Arch::PositionGM{});
                    // Keep the D512 four-piece LO128 path and the producing task's
                    // output geometry, LSE offset and flash-decode partial state.
                    epilogueRescaleO.template operator()<LseMode>(
                        gmOTensorTlaNow, gLse[pvTask.lseOffset], actualBlockShapePV, curTileMod, pipelineTileSeqNow,
                        (kvSTileRelIdxNow == 0), (kvSTileRelIdxNow == pvTask.kvSLoopCount - 1), pvReadyFlag, IsDN,
                        fmRowsPerHead, pvTask.qSBlockSize, pvTask.qNBlockSize, pvTask.lseHeadStride, pvTask.strideO,
                        pvTask.oHeadStride, swaDelStartRow, swaDelEndRow, swaQSeqlen, swaQSTileStart, gPartialO,
                        gPartialLse, AllowFD && pvTask.writePartial && !IsDN, pvTask.partialId, fdRowCapacity,
                        fdLseSubStride, 1.0f, d512);
                    pvTileMod = pvTileMod + 1U == MAX_CROSS_CORE_BUF_STAGES ? 0U : pvTileMod + 1U;
#endif
                    ++pvIssued;
                }
            }
            if (emptySpan) {
                // Every pending consumer is retired by the drain iterations above,
                // so it is safe to hand the epilogue UB to initOutputs now.
#ifdef __DAV_VEC__
                initOutputs.template operator()<LseMode>(gO[gmOffsetO], gLse[lseOffset], qSBlockSize, qNBlockSize,
                                                         lseHeadStride, embedV, static_cast<uint32_t>(strideO),
                                                         static_cast<uint32_t>(oHeadStride));
#endif
            }
            // Only tasks that issued softmax work consume a statistics slot.
            if (kvSLoopCount != 0U) {
                ++taskSeq;
            }
        }
        ReleaseSyncFlags<4, 4, 4>();
        if constexpr (AllowFD && !IsDN && qFormat == Format::TND && kvcacheType == CacheMode::pagedCache &&
                      maskCategory != MaskCategory::MASK_SWA) {
            if (AllowFD && flashDecodeFlag != 0U) {
                // All launched AIC/AIV blocks join after their partial DMAs
                // complete. Reuse the main kernel's UB only after this barrier.
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
                FlashDecodeCombine950<ElementO, LseMode> combine(resource);
                combine(params);
#endif
            }
        }
    }

    template <uint32_t QK_SM_MODE, uint32_t PV_RE_MODE, uint32_t SM_PV_MODE>
    __aicore__ inline void InitSyncFlags()
    {
#ifdef __DAV_CUBE__
        // same core sync between pipes
        // Query
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        // Key
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        // Value
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        // L0A
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        // L0B
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        // L0C
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        // cross core sync
        if constexpr (SM_PV_MODE == 4U) {
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(2);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(18);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(3);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(19);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(4);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(20);
        }
#endif
#ifdef __DAV_VEC__
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        // mask2index
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        // softmax
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        // mask
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        // rescale
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (QK_SM_MODE == 4U) {
            AscendC::CrossCoreSetFlag<QK_SM_MODE, PIPE_V>(0);
            AscendC::CrossCoreSetFlag<QK_SM_MODE, PIPE_V>(1);
        }
        if constexpr (PV_RE_MODE == 4U) {
            AscendC::CrossCoreSetFlag<PV_RE_MODE, PIPE_V>(5);
            if (otmpStages_ == 2U) {
                AscendC::CrossCoreSetFlag<PV_RE_MODE, PIPE_V>(6);
            }
        }
#endif
    }

    template <uint32_t QK_SM_MODE, uint32_t PV_RE_MODE, uint32_t SM_PV_MODE>
    __aicore__ inline void ReleaseSyncFlags()
    {
#ifdef __DAV_CUBE__
        // same core sync between pipes
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        if constexpr (QK_SM_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(0);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(1);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(16);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(17);
        }
        if constexpr (PV_RE_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(5);
            AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(21);
            if (otmpStages_ == 2U) {
                AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(6);
                AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(22);
            }
        }
#endif
#ifdef __DAV_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (SM_PV_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(2);
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(3);
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(4);
        }
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline uint64_t CalcCrossqkpvPrefixSumL0ABStages(uint32_t KvSTileIdx, uint32_t singleqkL0Stages,
                                                                uint32_t singlepvL0Stages, uint32_t kvSLoopNum,
                                                                bool isCurPhaseqk)
    {
        uint64_t prefixSumStages;
        if (isCurPhaseqk) {
            prefixSumStages = (KvSTileIdx <= PRE_LAUNCH)
                                  ? KvSTileIdx * singleqkL0Stages
                                  : KvSTileIdx * singleqkL0Stages + (KvSTileIdx - PRE_LAUNCH) * singlepvL0Stages;
        } else {
            prefixSumStages = (KvSTileIdx + PRE_LAUNCH < kvSLoopNum)
                                  ? (KvSTileIdx + 1 + PRE_LAUNCH) * singleqkL0Stages + KvSTileIdx * singlepvL0Stages
                                  : kvSLoopNum * singleqkL0Stages + KvSTileIdx * singlepvL0Stages;
        }
        return prefixSumStages;
    }

  private:
    Arch::ForwardResource950 resource;
};

template <class Kernel>
static __aicore__ __attribute__((noinline)) void
RunFAInferCold(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse,
               GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv, GM_ADDR workspace,
               GM_ADDR tiling, float scaleValue, float softcapValue, uint32_t numBlocks, uint32_t maxNumBlocksPerBatch,
               int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    const FAIKernelParams params{q, k, v, mask, blockTables, actualQseqlen, actualKvseqlen, seqUsedQ, seqUsedKv,
                                o, lse, workspace, tiling, scaleValue, softcapValue, numBlocks, maxNumBlocksPerBatch,
                                kvSeqlenAllocated, storage};
    Kernel faInfer;
    faInfer.template RunImpl<true, true, true>(params);
}

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap>
// SyncAll<false> in the kernel body requires batch-mode scheduling; without it,
// concurrent streams running other sync kernels can deadlock on core allocation.
__schedmode__(1) CATLASS_GLOBAL
    void FAInfer(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse,
                 GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv, GM_ADDR workspace,
                 GM_ADDR tiling, float scaleValue, float softcapValue, uint32_t numBlocks,
                 uint32_t maxNumBlocksPerBatch, int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    using ArchTag = Arch::Ascend950;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    static_assert(std::is_same_v<SMDtype, float>);
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = float;
    using ElementMask = uint8_t;
    // layout tags
    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    // S is rowMajor on UB(dst)
    using LayoutS = layout::RowMajor;
    // P is actually zN on UB(src), since there is no nd2nz in MTE1
    // To cater to the existing TileCopy class, a dummy rowMajor is used
    using LayoutPDummy = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    // OTmp is rowMajor on UB(dst)
    using LayoutOTmp = layout::RowMajor;
    // mask
    using LayoutMask = layout::RowMajor;
    // 处理单个tile内Q和K的matmul
    using L1TileShapeQK = Shape<Int<Q_BLK>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK =
        Gemm::MmadFlashAttentionQK<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, false>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, LayoutQ, ElementK, LayoutK, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;
    // Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueFAOnlineSoftmaxT<HasSoftcap>;
    using TileCopySoftmax = Epilogue::Tile::TileCopySoftmax<ArchTag, ElementMask, ElementP, LayoutMask, LayoutPDummy>;
    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType, TileCopySoftmax>;
    // 处理单个tile内P和Value的matmul
    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV =
        Gemm::MmadFlashAttentionPV<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, false>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;
    // rescale O
    using DispatchPolicyRescaleO = Epilogue::EpilogueFARescaleO;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementV, TileCopyRescaleO, Arch::PositionL0C>;

    using Kernel = FAIKernel950<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, kvFormat,
                                kvcacheType, kvcacheShape, maskCategory, cacheLayout, false, LseMode>;
    // Cross-group tail fusion is a masked-only decomposition: the unmasked path
    // runs the DN variant, which has no KV segments. The AICPU metadata applies
    // the same rule, so the batch/task mapping stays in sync.
    if constexpr (maskCategory != MaskCategory::NO_MASK) {
        const __gm__ FAInferTilingData* tilingData = reinterpret_cast<const __gm__ FAInferTilingData*>(tiling);
        const bool simpleFastPath = (tilingData->fusedCrossGroup == 0U) &&
                                    !fa950_plan::IsD512(tilingData->embeddingSize, tilingData->embeddingSizeV) &&
                                    (tilingData->flashDecodeFlag == 0U);
        if (!simpleFastPath) {
            RunFAInferCold<Kernel>(q, k, v, mask, blockTables, o, lse, actualQseqlen, actualKvseqlen, seqUsedQ, seqUsedKv,
                                  workspace, tiling, scaleValue, softcapValue, numBlocks, maxNumBlocksPerBatch,
                                  kvSeqlenAllocated, storage);
            return;
        }
    }
    const FAIKernelParams params{q, k, v, mask, blockTables, actualQseqlen, actualKvseqlen, seqUsedQ, seqUsedKv,
                                o, lse, workspace, tiling, scaleValue, softcapValue, numBlocks, maxNumBlocksPerBatch,
                                kvSeqlenAllocated, storage};
    Kernel faInfer;
    if constexpr (maskCategory != MaskCategory::NO_MASK) {
        faInfer.template RunImpl<false, false, false>(params);
    } else {
        faInfer.template RunImpl<false, true, true>(params);
    }
}

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap>
__schedmode__(1) CATLASS_GLOBAL
    void FAInferDn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse,
                   GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv,
                   GM_ADDR workspace, GM_ADDR tiling, float scaleValue, float softcapValue, uint32_t numBlocks,
                   uint32_t maxNumBlocksPerBatch, int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    using ArchTag = Arch::Ascend950;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    static_assert(std::is_same_v<SMDtype, float>);
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = float;
    using ElementMask = uint8_t;
    using LayoutK = layout::RowMajor;
    using LayoutQ = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutPDummy = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutMask = layout::RowMajor;
    using L1TileShapeQK = Shape<Int<128>, Int<Q_BLK>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK =
        Gemm::MmadFlashAttentionQK<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, true>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementK, LayoutK, ElementQ, LayoutQ, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementK, ElementQ,
                                                  ElementS, void, TileCopyQK>;
    // Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueFAOnlineSoftmaxT<HasSoftcap>;
    using TileCopySoftmax = Epilogue::Tile::TileCopySoftmax<ArchTag, ElementMask, ElementP, LayoutMask, LayoutPDummy>;
    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType, TileCopySoftmax>;
    // 处理单个tile内P和Value的matmul
    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV =
        Gemm::MmadFlashAttentionPV<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, true>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;
    // rescale O
    using DispatchPolicyRescaleO = Epilogue::EpilogueFARescaleO;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementV, TileCopyRescaleO, Arch::PositionL0C>;

    using Kernel = FAIKernel950<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, kvFormat,
                                kvcacheType, kvcacheShape, maskCategory, cacheLayout, true, LseMode>;
    FAIKernelParams params{q,
                           k,
                           v,
                           mask,
                           blockTables,
                           actualQseqlen,
                           actualKvseqlen,
                           seqUsedQ,
                           seqUsedKv,
                           o,
                           lse,
                           workspace,
                           tiling,
                           scaleValue,
                           softcapValue,
                           numBlocks,
                           maxNumBlocksPerBatch,
                           kvSeqlenAllocated,
                           storage};
    Kernel faInfer;
    faInfer(params);
}
