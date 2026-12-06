// Copyright (c) 2026, Minghua Shen.
//
// FA3 metadata and tensor views driving the CANN arch35 MXFP8 prefill device blocks.
// The Cube/Vector policies, layouts, Fixpipe operations and VF are the same
// templates used by FIA. No FIA host operator or additional launch is involved.
#pragma once

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#include "kernel_operator_list_tensor_intf.h"
#include "fia_public_define_arch35.h"
#include "op_kernel/arch35/util_regbase.h"
using namespace AscendC::Reg;
using namespace regbaseutil;
#include "op_kernel/arch35/attenmask_gs1_arch35.h"
#include "flash_attention_score_block_cube_fused_infer.h"
#include "fia_kernel_fullquant_mx.h"
#endif

namespace fa_mxfp8::kernel::fusion_layout {

// The device blocks accept compact token/head rows. The FA3 single-Q kernel
// also supports arbitrary strides, local windows, softcap and split reduction.
inline bool CompactRows(int64_t tokenStride, int64_t headStride, uint32_t heads, uint32_t width)
{
    return tokenStride == static_cast<int64_t>(heads) * width && (heads == 1 || headStride == width);
}

inline bool HeadMajorPages(const Mxfp8FwdLaunchArgs& a)
{
    if (!a.page_size) {
        return false;
    }
    const bool oneHead = a.num_heads_kv == 1;
    return a.k_s1 == 128 && a.v_s1 == 128 && a.kscale_s1 == 4 && a.vscale_s1 == 256 &&
           (oneHead || (a.k_s2 == a.page_size * 128 && a.v_s2 == a.page_size * 128 &&
                        a.kscale_s2 == a.page_size * 4 && a.vscale_s2 == (a.page_size / 64) * 256));
}

inline bool Supports(const Mxfp8FwdLaunchArgs& a)
{
    if (a.head_dim != 128 || a.head_dim_v != 128 || a.has_softcap || a.is_local ||
        a.softmax_scale <= 0 || a.num_splits > 1 || a.q_capacity < kQBlockRows ||
        (a.page_size && a.page_table_s1 != 1)) {
        return false;
    }
    const bool qPacked = a.layout == kLayoutTnd;
    const bool kPacked = a.k_s3 == 0;
    if (!CompactRows(qPacked ? a.q_s0 : a.q_s1, qPacked ? a.q_s1 : a.q_s2, a.num_heads_q, 128) ||
        !CompactRows(qPacked ? a.qscale_s0 : a.qscale_s1, qPacked ? a.qscale_s1 : a.qscale_s2, a.num_heads_q, 4)) {
        return false;
    }
    if (HeadMajorPages(a)) {
        return true;
    }
    return CompactRows(kPacked ? a.k_s0 : a.k_s1, kPacked ? a.k_s1 : a.k_s2, a.num_heads_kv, 128) &&
           CompactRows(kPacked ? a.v_s0 : a.v_s1, kPacked ? a.v_s1 : a.v_s2, a.num_heads_kv, 128) &&
           CompactRows(kPacked ? a.kscale_s0 : a.kscale_s1, kPacked ? a.kscale_s1 : a.kscale_s2, a.num_heads_kv, 4) &&
           CompactRows(kPacked ? a.vscale_s0 : a.vscale_s1, kPacked ? a.vscale_s1 : a.vscale_s2, a.num_heads_kv, 256);
}

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)

__aicore__ inline bool LivePlanSupported(const Mxfp8FwdLaunchArgs& a)
{
    const auto h = Bind<uint32_t>(a.metadata);
    if (!MxPlanMatches(a, h) || h.GetValue(offsetof(Mxfp8MetadataHeader, num_splits) / 4) != 1 ||
        h.GetValue(offsetof(Mxfp8MetadataHeader, has_q_padding) / 4)) {
        return false;
    }
    const auto qlen = Bind<int32_t>(a.metadata + Mxfp8OffsetQLengths(a.batch));
    const auto klen = Bind<int32_t>(a.metadata + Mxfp8OffsetKvLengths(a.batch));
    for (uint32_t seq = 0; seq < a.batch; ++seq) {
        const int32_t q = qlen.GetValue(seq);
        const int32_t k = klen.GetValue(seq);
        if (q == 0) {
            continue;
        }
        if (k <= 0 || (a.causal && q > k)) {
            return false; // FA3 defines masked-empty rows as zero O and +inf LSE.
        }
        if (a.page_size) {
            const auto table = Bind<int32_t>(a.page_table)[static_cast<int64_t>(seq) * a.page_table_s0];
            for (uint32_t pg = 0; pg < (static_cast<uint32_t>(k) + a.page_size - 1) / a.page_size; ++pg) {
                if (static_cast<uint32_t>(table.GetValue(pg)) >= a.k_blocks) {
                    return false; // FA3 defines invalid pages as zero K/V.
                }
            }
        }
    }
    return true;
}

struct NoDecode {
    __aicore__ explicit NoDecode(const AttentionCommon::ConstInfo_t&) {}
};

constexpr auto kTnd = LayOutTypeEnum::LAYOUT_TND;
constexpr auto kS1 = S1TemplateType::Aligned128;
constexpr auto kS2 = S2TemplateType::Aligned512;
constexpr auto kD = DTemplateType::Aligned128;

template <uint8_t KvLayout>
using Cube = std::conditional_t<g_coreType == AscendC::AIC,
    BaseApi::FAFullQuantMxBlockCube<fp8_e4m3fn_t, float, kTnd, kS1, kS2, kD, kD, false, KvLayout, false, true, true>,
    BaseApi::FAFullQuantMxBlockCubeDummy<fp8_e4m3fn_t, float, kTnd, kS1, kS2, kD, kD, false, KvLayout, false, true, true>>;

template <uint8_t KvLayout, bool Causal>
using Vector = std::conditional_t<g_coreType == AscendC::AIV,
    BaseApi::FAFullQuantMxBlockVec<fp8_e4m3fn_t, float, bfloat16_t, kTnd, kTnd, kS1, kS2, kD, kD,
                                   PseTypeEnum::PSE_NONE_TYPE, Causal, false, false, KvLayout, false, false, true, true>,
    BaseApi::FAFullQuantMxBlockVecDummy<fp8_e4m3fn_t, float, bfloat16_t, kTnd, kTnd, kS1, kS2, kD, kD,
                                   PseTypeEnum::PSE_NONE_TYPE, Causal, false, false, KvLayout, false, false, true, true>>;

template <uint8_t KvLayout, bool Causal>
using Prefill = BaseApi::FlashAttentionFullQuantMxKernel<Cube<KvLayout>, Vector<KvLayout, Causal>, NoDecode>;

template <typename Tensor, typename T>
__aicore__ inline void BindPointer(Tensor& tensor, T* pointer)
{
    tensor.gmTensor.SetGlobalBuffer(pointer);
}

template <uint8_t KvLayout, bool Causal>
__aicore__ inline void BindSequence(Prefill<KvLayout, Causal>& f, const Mxfp8FwdLaunchArgs& a, uint32_t seq,
                                    int64_t qBase, uint32_t qLen, uint32_t kvLen)
{
    auto& c = f.constInfo;
    c.s1Size = qLen;
    c.s2Size = kvLen;
    f.actSeqLensQ = qLen;
    f.actSeqLensKv = kvLen;
#ifdef __DAV_CUBE__
    auto& cube = f.cubeBlock;
    const bool tnd = a.layout == kLayoutTnd;
    const int64_t qOff = tnd ? qBase * a.q_s0 : static_cast<int64_t>(seq) * a.q_s0;
    const int64_t qsOff = tnd ? qBase * a.qscale_s0 : static_cast<int64_t>(seq) * a.qscale_s0;
    BindPointer(cube.queryGm, reinterpret_cast<__gm__ fp8_e4m3fn_t*>(a.q) + qOff);
    BindPointer(cube.queryScaleGm, reinterpret_cast<__gm__ fp8_e8m0_t*>(a.q_scale) + qsOff);
    // Every view begins at this sequence. FIA's TND calculators use bIdx=0
    // (prefix zero), with the physical prefix already accounted for here.
    cube.queryGm.offsetCalculator.gmLayout.MakeLayout(qLen, a.num_heads_q, 1, 128);
    cube.queryScaleGm.offsetCalculator.gmLayout.MakeLayout(qLen, a.num_heads_q, 1, 4);
    if constexpr (KvLayout != 0) {
        auto table = Bind<int32_t>(a.page_table)[static_cast<int64_t>(seq) * a.page_table_s0];
        cube.keyGm.offsetCalculator.Init(a.num_heads_kv, a.page_size, 128, table, a.max_blocks, a.k_s0);
        cube.valueGm.offsetCalculator.Init(a.num_heads_kv, a.page_size, 128, table, a.max_blocks, a.v_s0);
        cube.keyScaleGm.offsetCalculator.Init(a.num_heads_kv, a.page_size, 4, table, a.max_blocks, a.kscale_s0);
        cube.valueScaleGm.offsetCalculator.Init(a.num_heads_kv, a.page_size / 64, 256, table, a.max_blocks, a.vscale_s0);
        BindPointer(cube.keyGm, reinterpret_cast<__gm__ fp8_e4m3fn_t*>(a.k));
        BindPointer(cube.valueGm, reinterpret_cast<__gm__ fp8_e4m3fn_t*>(a.v));
        BindPointer(cube.keyScaleGm, reinterpret_cast<__gm__ fp8_e8m0_t*>(a.k_scale));
        BindPointer(cube.valueScaleGm, reinterpret_cast<__gm__ fp8_e8m0_t*>(a.v_scale));
    } else {
        const bool packedKv = a.k_s3 == 0;
        const int64_t row = packedKv ? Bind<uint32_t>(a.metadata + Mxfp8OffsetKvPrefix(a.batch)).GetValue(seq) : seq;
        const int64_t chunk = packedKv ? Bind<uint32_t>(a.metadata + Mxfp8OffsetVscalePrefix(a.batch)).GetValue(seq) : seq;
        BindPointer(cube.keyGm, reinterpret_cast<__gm__ fp8_e4m3fn_t*>(a.k) + row * a.k_s0);
        BindPointer(cube.valueGm, reinterpret_cast<__gm__ fp8_e4m3fn_t*>(a.v) + row * a.v_s0);
        BindPointer(cube.keyScaleGm, reinterpret_cast<__gm__ fp8_e8m0_t*>(a.k_scale) + row * a.kscale_s0);
        BindPointer(cube.valueScaleGm, reinterpret_cast<__gm__ fp8_e8m0_t*>(a.v_scale) + chunk * a.vscale_s0);
        cube.keyGm.offsetCalculator.gmLayout.MakeLayout(kvLen, a.num_heads_kv, 128);
        cube.valueGm.offsetCalculator.gmLayout.MakeLayout(kvLen, a.num_heads_kv, 128);
        cube.keyScaleGm.offsetCalculator.gmLayout.MakeLayout(kvLen, a.num_heads_kv, 4);
        cube.valueScaleGm.offsetCalculator.gmLayout.MakeLayout((kvLen + 63) / 64, a.num_heads_kv, 256);
    }
#else
    f.vecFaBlock.attentionOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.out) + qBase * a.num_heads_q * 128);
#endif
}

template <uint8_t KvLayout, bool Causal>
__aicore__ inline void Run(const Mxfp8FwdLaunchArgs& a)
{
    fa_base_matmul::ResetIdCounter();
    TPipe pipe;
    Prefill<KvLayout, Causal> f;
    auto& c = f.constInfo;
    c = {};
    c.bSize = 1;
    c.n2Size = a.num_heads_kv;
    c.gSize = a.num_heads_q / a.num_heads_kv;
    c.realGSize = 1;
    c.realN2Size = a.num_heads_q;
    c.bN2End = c.realN2Size;
    c.dSize = c.dSizeV = c.dBasicBlock = 128;
    c.blockSize = a.page_size;
    c.maxBlockNumPerBatch = a.max_blocks;
    c.scaleValue = a.softmax_scale;
    c.sparseMode = Causal ? fa_base_vector::RIGHT_DOWN_CAUSAL : fa_base_vector::DEFAULT_MASK;
    c.preTokens = 0x7fffffff;
    c.nextTokens = Causal ? 0 : 0x7fffffff;
    c.isSoftmaxLseEnable = a.lse != 0;
    c.coreNum = a.launch_cores;
#ifdef __DAV_CUBE__
    c.aicIdx = GetBlockIdx();
#else
    c.aivIdx = GetBlockIdx();
    c.aicIdx = c.aivIdx / GetSubBlockNum();
    c.subBlockIdx = GetSubBlockIdx();
#endif
    const auto header = Bind<uint32_t>(a.metadata);
    const uint64_t legacyBytes = Mxfp8MetadataBytes(a.batch, a.split_capacity);
    const auto bytes = Bind<uint64_t>(a.metadata + offsetof(Mxfp8MetadataHeader, total_bytes));
    uint32_t begin, end;
    if (a.has_fia_ranges && bytes.GetValue(0) == legacyBytes + Mxfp8FiaPlanExtra(a.block_dim) &&
        header.GetValue(offsetof(Mxfp8MetadataHeader, causal) / 4) == a.causal &&
        !header.GetValue(offsetof(Mxfp8MetadataHeader, is_local) / 4) &&
        !header.GetValue(offsetof(Mxfp8MetadataHeader, has_softcap) / 4)) {
        const auto ranges = Bind<uint32_t>(a.metadata + legacyBytes);
        const uint32_t index = c.aicIdx * (sizeof(Mxfp8FiaCoreRange) / sizeof(uint32_t));
        begin = ranges.GetValue(index);
        end = ranges.GetValue(index + 1);
    } else {
        // A copied v4 plan or a plan prepared with different mask options
        // still drives the new device blocks using contiguous whole-Q rows.
        const uint64_t tasks = header.GetValue(offsetof(Mxfp8MetadataHeader, total_tasks) / 4);
        begin = tasks * c.aicIdx / a.launch_cores;
        end = tasks * (c.aicIdx + 1) / a.launch_cores;
    }
    if (begin >= end) {
        return;
    }
    f.pipe = &pipe;
    __gm__ uint8_t* workspace = nullptr;
    f.InitMMResBuf(workspace);
    f.CrossCoreBufferInit();
#ifdef __DAV_CUBE__
    f.cubeBlock.tPipe = &pipe;
    f.cubeBlock.l1BufferManagerPtr = &f.l1BufferManager;
    f.cubeBlock.InitBuffers();
    f.cubeBlock.AllocEventID();
#else
    f.vecFaBlock.InitVecBlock(&pipe, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<__gm__ uint8_t*>(a.lse),
                             reinterpret_cast<__gm__ uint8_t*>(a.out), nullptr);
    f.vecFaBlock.InitBuffers();
    f.vecFaBlock.AllocEventID();
#endif
    RunInfoX ring[3];
    uint32_t issued = 0, retired = 0;
    const auto retire = [&]() __aicore__ {
        auto& oldest = ring[retired % 3];
#ifdef __DAV_CUBE__
        f.ComputeMm2(oldest);
#else
        f.ComputeVec2(oldest);
#endif
        ++retired;
    };
    const auto qstarts = Bind<int32_t>(a.metadata + Mxfp8OffsetQStarts(a.batch));
    const auto qlens = Bind<int32_t>(a.metadata + Mxfp8OffsetQLengths(a.batch));
    const auto klens = Bind<int32_t>(a.metadata + Mxfp8OffsetKvLengths(a.batch));
    uint64_t firstTask = 0;
    for (uint32_t seq = 0; seq < a.batch && firstTask < end; ++seq) {
        const uint32_t qLen = qlens.GetValue(seq);
        const uint32_t kvLen = klens.GetValue(seq);
        const int64_t qBase = qstarts.GetValue(seq);
        const uint32_t qTiles = (qLen + 127) / 128;
        const uint64_t tasks = static_cast<uint64_t>(qTiles) * a.num_heads_q;
        if (firstTask + tasks <= begin) {
            firstTask += tasks;
            continue;
        }
        const uint64_t start = begin > firstTask ? begin - firstTask : 0;
        const uint64_t limit = end - firstTask < tasks ? end - firstTask : tasks;
        firstTask += tasks;
        BindSequence<KvLayout, Causal>(f, a, seq, qBase, qLen, kvLen);
        for (uint64_t task = start; task < limit; ++task) {
            const uint32_t tile = task % qTiles;
            const uint32_t head = task / qTiles;
            if constexpr (Causal) {
                f.CalcCurS2StartEndWithSparse(head, tile);
            } else {
                f.CalcCurS2StartEndNoSparse(head, tile);
            }
            ++f.mloop;
            const uint32_t first = f.curS2Start;
            const uint32_t last = f.curS2End;
            for (uint32_t outer = first; outer < last; ++outer) {
                auto& info = ring[issued % 3];
                if (outer - first < 3) {
                    f.CalcParams(issued, head, tile, outer, info);
                } else {
                    // This slot already describes the same Q tile and head.
                    // Advance just the fields that depend on the KV block.
                    constexpr uint32_t block = Prefill<KvLayout, Causal>::s2BaseSize;
                    info.loop = issued;
                    info.s2Idx = outer * block;
                    info.actSingleLoopS2Size = min(block, kvLen - info.s2Idx);
                    info.actSingleLoopS2SizeAlign = AttentionCommon::Align(
                        info.actSingleLoopS2Size, static_cast<uint32_t>(BaseApi::FA_BYTE_BLOCK / sizeof(fp8_e4m3fn_t)));
                    info.isFirstS2Loop = false;
                    info.isLastS2Loop = outer + 1 == last;
                }
                const uint32_t halves = (info.actSingleLoopS2Size + 255) / 256;
#ifdef __DAV_CUBE__
                for (uint32_t half = 0; half < halves; ++half) {
                    f.ComputeMm1(info, half);
                }
#else
                // FIA's public LSE order is [T,H]; FA3 promises [H,T] for
                // packed Q and [B,H,S] otherwise. Give its existing LSE VF/DMA
                // a contiguous group of qLen values for this head. Its 2D DMA
                // reads the same 32-byte-spaced UB rows and writes them in the
                // public FA3 order. The QK mask still uses the true row index.
                RunInfoX vecInfo = info;
                if (info.isLastS2Loop && a.lse) {
                    const int64_t lseOffset = a.layout == kLayoutTnd ? static_cast<int64_t>(head) * a.q_rows + qBase :
                        (static_cast<int64_t>(seq) * a.num_heads_q + head) * a.q_rows;
                    f.vecFaBlock.softmaxLseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.lse) + lseOffset);
                    c.realN2Size = 1;
                    c.realGSize = qLen;
                    vecInfo.realN2Idx = 0;
                }
                for (uint32_t half = 0; half < halves; ++half) {
                    f.ComputeVec1(vecInfo, half);
                }
                c.realN2Size = a.num_heads_q;
                c.realGSize = 1;
#endif
                ++issued;
                if (issued - retired == 3) {
                    retire();
                }
            }
        }
        // Outstanding PV tasks still refer to this sequence's K/V and O bases.
        while (retired < issued) {
            retire();
        }
    }
#ifdef __DAV_CUBE__
    f.cubeBlock.FreeEventID();
#else
    f.vecFaBlock.FreeEventID();
#endif
    f.CrossCoreBufferUnInit();
}
#endif
} // namespace fa_mxfp8::kernel::fusion_layout
