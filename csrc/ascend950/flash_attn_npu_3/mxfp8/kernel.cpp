// Copyright (c) 2026, Minghua Shen.
// Portions Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Native MXFP8 (E4M3FN data + E8M0 group scales) forward kernel for Ascend 950
// (NpuArch 3510), for FA3 inference.
//
// The Cube computes transposed QK and PV with MXFP8 operands. Two vector
// subblocks process 64 query rows each, apply the position mask, and maintain
// FP32 online softmax state. Each outer block contains up to 512 keys.
// Each 256-key half uses an ln(2)-rounded row maximum and casts P directly
// to E4M3FN. The Cube applies the first half's E8M0 correction while
// accumulating the four 128-key PV products in L0C. Following BF16 FA3,
// both cores keep a two-group lookahead across head, Q block and split boundaries.

// Split tasks write FP32 maxima, sums and unnormalized numerators. The merge
// combines these by physical query row and head. An empty row produces zero O
// and positive-infinity LSE. The AICPU metadata supplies live lengths.

#include <cstdint>

#include "abi.h"
#include "kernel_operator.h"
#include "split_merge.hpp"
#include "vector_exact.hpp"

using namespace AscendC;

namespace fa_mxfp8 {
namespace kernel {

// ---------------------------------------------------------------------------
// Constants and buffer layout (offsets in bytes unless noted).
// ---------------------------------------------------------------------------
constexpr uint32_t kFractalRows = 16;
constexpr uint32_t kMaxDim = 192;
constexpr float kMinusInf = -__builtin_inff();
constexpr float kPlusInf = __builtin_inff();

// Cross-core / cross-sub-block flag ids. Convention (hardware-validated by the
// native FA4 kernel): the AIV sub-block id resolves the flag sub-relatively
// (+16 for sub 1); the cube sets/waits BOTH ids. All channels must satisfy
// channel + 16 < 32. Score slots are returned after their last Vector read.
constexpr uint32_t kOuterTiles = 4;
constexpr uint32_t kPrelaunch = 2; // Issue two later groups before retiring a PV, including across Q tasks.
constexpr uint32_t kPhases = kPrelaunch + 1;
constexpr uint32_t kScoreSlots = 3; // Two tiles can be read together while FIX writes the third.
constexpr uint16_t kScoreReady = 0;
constexpr uint16_t kScoreFree = kScoreReady + kScoreSlots;
constexpr uint16_t kHalfReady = kScoreFree + kScoreSlots; // Two P/scale releases per L1 phase.
constexpr uint16_t kPvReady = kHalfReady + 2 * kPhases;
constexpr uint16_t kPvConsumed = kPvReady + 1;
static_assert(kPvConsumed + 16 < 32, "flag space overflow");

constexpr uint32_t kSplitDmaBytes = 2 * 64 * 32;
constexpr uint32_t kExScoreUb = kSplitDmaBytes;
constexpr uint32_t kScoreSlotUb = 128 * 64 * sizeof(float);
constexpr uint32_t kPSlot = 128 * 64;
constexpr uint32_t kOuterProbUb = kExScoreUb + kScoreSlots * kScoreSlotUb;
constexpr uint32_t kOuterPvUb = kOuterProbUb + 2 * kPSlot;

// Offsets within the per-AIV state. Each vector contains 64 query rows.
struct MxState {
    static constexpr uint32_t width = 64 * sizeof(float);
    enum Offset : uint32_t {
        maximum = 0, firstBasis = width, alpha = 2 * width, denominator = 3 * width,
        bad = 4 * width, lastBasis = 5 * width, firstCorrection = 6 * width, firstSum = 7 * width,
        tileMax = 8 * width, firstPackedScale = 12 * width, unitPackedScale = 13 * width,
        lastSum = 14 * width, lse = 15 * width, size = 16 * width
    };
};
// Softmax for a new task can start before the last PV of the previous task.
// Only the running correction and the final row statistics need to survive.
struct SavedRows {
    enum Offset : uint32_t {
        alpha = 0, maximum = MxState::width, denominator = 2 * MxState::width,
        bad = 3 * MxState::width, size = 4 * MxState::width
    };
};
constexpr uint32_t kOutputBytes = 64 * (kMaxDim + 16) * sizeof(bfloat16_t);
static_assert(kOuterPvUb + 2 * kMaxDim * 64 * sizeof(float) + MxState::size +
                  kPhases * SavedRows::size + kOutputBytes <= 248 * 1024, "AIV layout overflow");

// L1 offsets. A slot holds one 128-token K/V or P tile and its own scales.
constexpr uint32_t kOperandSlotL1 = kMaxDim * 128;
constexpr uint32_t kQkScaleSlotL1 = 128 * (kMaxDim / 32);
constexpr uint32_t kQL1 = 0;
constexpr uint32_t kKL1 = kQL1 + kOperandSlotL1;
constexpr uint32_t kVScaleSlotL1 = 4 * kMaxDim; // Two 64-token chunks, each D E8M0 pairs.
constexpr uint32_t kPSlotL1 = 16384;
constexpr uint32_t kPScaleSlotL1 = 512;

struct MxL1Layout {
    static constexpr uint32_t slots = 2; // Independent K and V DMA ping-pong buffers.
    static constexpr uint32_t pSlots = kPhases * kOuterTiles;
    static constexpr uint32_t value = kKL1 + slots * kOperandSlotL1;
    static constexpr uint32_t qScale = value + slots * kOperandSlotL1;
    static constexpr uint32_t kScale = qScale + 2048;
    static constexpr uint32_t vScale = kScale + slots * kQkScaleSlotL1;
    static constexpr uint32_t probability = vScale + slots * kVScaleSlotL1;
    static constexpr uint32_t pScale = probability + pSlots * kPSlotL1;
    static_assert(vScale + slots * kVScaleSlotL1 <= probability, "V scales overlap P");
    static_assert(pScale + pSlots * kPScaleSlotL1 <= 512 * 1024, "L1 layout overflow");
};

// L0A/L0B/L0C offsets (bytes).
constexpr uint32_t kL0AK = 0;     // K tile D*128 (max 24576)
constexpr uint32_t kL0AV = 24576; // V tile D*128
constexpr uint32_t kL0BQ = 0;     // Q tile D*128
constexpr uint32_t kL0BP = 24576; // P tile 128*128
constexpr uint32_t kScoreSlotL0C = 128 * 128 * sizeof(float);
constexpr uint32_t kPvL0C = 2 * kScoreSlotL0C;

// ---------------------------------------------------------------------------
// Shared helpers (scalar-safe; usable from both AIC and AIV).
// ---------------------------------------------------------------------------

template <class T>
__aicore__ inline GlobalTensor<T> Bind(uint64_t address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    return tensor;
}

template <class T>
__aicore__ inline T ReadField(uint64_t address, size_t offset)
{
    return Bind<T>(address + offset).GetValue(0);
}

#define MX_READ_FIELD(Type, Field, Address) ReadField<decltype(Type::Field)>(Address, offsetof(Type, Field))

__aicore__ inline Mxfp8CombineDescriptor ReadCombine(uint64_t address)
{
    Mxfp8CombineDescriptor combine{};
    combine.row_max_bytes = MX_READ_FIELD(Mxfp8CombineDescriptor, row_max_bytes, address);
    combine.row_sum_bytes = MX_READ_FIELD(Mxfp8CombineDescriptor, row_sum_bytes, address);
    combine.partial_o_bytes = MX_READ_FIELD(Mxfp8CombineDescriptor, partial_o_bytes, address);
    combine.row_max_s0 = MX_READ_FIELD(Mxfp8CombineDescriptor, row_max_s0, address);
    combine.row_max_s1 = MX_READ_FIELD(Mxfp8CombineDescriptor, row_max_s1, address);
    combine.partial_o_s0 = MX_READ_FIELD(Mxfp8CombineDescriptor, partial_o_s0, address);
    combine.partial_o_s1 = MX_READ_FIELD(Mxfp8CombineDescriptor, partial_o_s1, address);
    combine.partial_o_s2 = MX_READ_FIELD(Mxfp8CombineDescriptor, partial_o_s2, address);
    return combine;
}

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

template <pipe_t Pipe>
__aicore__ inline void SignalSubs(uint16_t flag)
{
    CrossCoreSetFlag<4, Pipe>(flag);
    CrossCoreSetFlag<4, Pipe>(flag + 16);
}

template <pipe_t Pipe>
__aicore__ inline void WaitSubs(uint16_t flag)
{
    CrossCoreWaitFlag<4, Pipe>(flag);
    CrossCoreWaitFlag<4, Pipe>(flag + 16);
}

__aicore__ inline void FillL1(uint32_t offset, uint32_t bytes, uint16_t value)
{
    LocalTensor<uint16_t> dst(TPosition::A1, offset, bytes / sizeof(uint16_t));
    InitConstValueParams<uint16_t> p;
    p.repeatTimes = 1;
    p.blockNum = bytes / 32;
    p.dstGap = 0;
    p.initValue = value;
    Fill(dst, p);
}

// ND -> NZ data tile copy (proven native FA4 primitive). pitch = actual token
// stride in elements (independent GM strides, per-call args).
__aicore__ inline void CopyOperand(LocalTensor<fp8_e4m3fn_t> dst, GlobalTensor<fp8_e4m3fn_t> src, uint32_t rows,
                                   uint32_t tileRows, int64_t pitch, uint32_t dim)
{
    Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = dim;
    p.srcDValue = static_cast<uint64_t>(pitch);
    p.dstNzC0Stride = tileRows;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}

// Q/K MX scale: [.., D/64, 2] per row -> L1 NZ pair layout.
__aicore__ inline void CopyQkScale(LocalTensor<fp8_e8m0_t> dst, GlobalTensor<uint8_t> src, uint32_t rows, int64_t pitch,
                                   uint32_t kGroups)
{
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = kGroups / 2;
    p.dValue = rows;
    p.srcDValue = pitch / 2;
    p.dstNzC0Stride = kGroups / 2;
    p.dstNzNStride = 1;
    DataCopy(dst.ReinterpretCast<half>(), src.ReinterpretCast<half>(), p);
}

// V MX scale: [.., D, 2] per 64-token chunk -> L1 NZ layout.
__aicore__ inline void CopyVScale(LocalTensor<fp8_e8m0_t> dst, GlobalTensor<uint8_t> src, uint32_t rows, int64_t pitch,
                                  uint32_t dim)
{
    Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = (rows + 63) / 64;
    p.dValue = dim;
    p.srcDValue = pitch / 2;
    p.dstNzC0Stride = 2;
    p.dstNzNStride = 1;
    DataCopy(dst.ReinterpretCast<half>(), src.ReinterpretCast<half>(), p);
}

// L1 -> L0 MX load with E8M0 group scales (proven native FA4 primitive).
__aicore__ inline void LoadMx(LocalTensor<mx_fp8_e4m3_t> dst, LocalTensor<fp8_e4m3fn_t> data,
                              LocalTensor<fp8_e8m0_t> scale, uint32_t rows, bool transpose, uint32_t kGroups)
{
    LoadData2DParamsV2 load;
    // V data transposes from [128 keys, D channels] while its scales
    // already describe the destination [D channels, four key groups].
    load.mStep = transpose ? 128 / kFractalRows : rows / kFractalRows;
    load.kStep = transpose ? rows / 32 : kGroups;
    load.srcStride = load.mStep;
    load.dstStride = rows / kFractalRows;
    load.ifTranspose = transpose;

    LoadData2DMxParams mx;
    mx.xStep = rows / kFractalRows;
    mx.yStep = kGroups / 2;
    mx.srcStride = kGroups / 2;
    mx.dstStride = kGroups / 2;
    LoadData(dst, data, scale, load, mx);
}

// Split the DN tile along N. Each AIV keeps a 64-column UB pitch.
__aicore__ inline void CopyCubeTileToAiv(uint32_t dst, uint32_t src, uint32_t rows, uint32_t queryCols)
{
    LocalTensor<float> d(TPosition::VECCALC, dst, rows * 64);
    LocalTensor<float> s(TPosition::CO1, src, rows * queryCols);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p;
    p.nSize = queryCols;
    p.mSize = rows;
    p.srcStride = rows;
    p.dstStride = 64;
    p.quantPre = QuantMode_t::NoQuant;
    p.reluEn = false;
    p.unitFlag = 0;
    p.dualDstCtl = 2;
    p.subBlockId = false;
    p.params.ndNum = 1;
    constexpr static FixpipeConfig cfg = {CO2Layout::ROW_MAJOR, true};
    Fixpipe<float, float, cfg>(d, s, p);
}

#ifdef __DAV_VEC__
// Each AIV writes its query columns to a compact L1 P tile.
__aicore__ inline void CopyMxProbToL1(uint32_t slot, uint32_t probUb, uint32_t sub, uint32_t cols)
{
    LocalTensor<uint32_t> src(TPosition::VECCALC, probUb, 2048);
    LocalTensor<uint32_t> dst(TPosition::A1, MxL1Layout::probability + slot * kPSlotL1 + sub * cols * 32, 4096);
    DataCopy(dst, src, DataCopyParams(4, cols, 64 - cols, cols));
}

__aicore__ inline void PublishMxScales(uint32_t firstSlot, uint32_t tiles, uint32_t scaleUb, uint32_t sub,
                                     uint32_t cols)
{
    LocalTensor<uint8_t> src(TPosition::VECCALC, scaleUb, 256);
    Fence<HardEvent::V_MTE3>();
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t slot = firstSlot + i;
        LocalTensor<uint8_t> dst(TPosition::A1, MxL1Layout::pScale + slot * kPScaleSlotL1 + sub * cols * 4, 256);
        DataCopy(dst, src, DataCopyParams(cols / 8, 1, 0, 0));
    }
}
#endif

// Tile-aligned KV loop range for one (task, split): visible interval intersected
// with the split tile delimiters. Returns the tile count (0 = empty task).
__aicore__ inline uint32_t TaskKvRange(uint32_t queryStart, int32_t rows, int32_t qlen, int32_t klen,
                                       int64_t windowLeft, int64_t windowRight, bool splitMode, uint32_t split,
                                       uint32_t numSplits, uint32_t tKv, uint64_t splitDescAddr, uint32_t* kvLo,
                                       uint32_t* kvHi)
{
    const auto visible = MxVisibleKeys(queryStart, rows, qlen, klen, windowLeft, windowRight);
    if (visible.begin >= visible.end) {
        *kvLo = 0;
        *kvHi = 0;
        return 0;
    }
    uint32_t loTile = visible.begin / kKvBlockRows;
    uint32_t hiTile = (visible.end + kKvBlockRows - 1) / kKvBlockRows;
    if (splitMode) {
        const uint64_t addr = splitDescAddr + split * sizeof(Mxfp8SplitDescriptor);
        const uint32_t begin = MX_READ_FIELD(Mxfp8SplitDescriptor, kv_begin, addr);
        const uint32_t end = MX_READ_FIELD(Mxfp8SplitDescriptor, kv_end, addr);
        const uint32_t sLo = static_cast<uint32_t>(static_cast<uint64_t>(begin) * tKv / numSplits);
        const uint32_t sHi = static_cast<uint32_t>(static_cast<uint64_t>(end) * tKv / numSplits);
        loTile = loTile > sLo ? loTile : sLo;
        hiTile = hiTile < sHi ? hiTile : sHi;
    }
    *kvLo = loTile * 128;
    *kvHi = (hiTile * 128 < static_cast<uint32_t>(klen)) ? (hiTile * 128) : static_cast<uint32_t>(klen);
    if (*kvLo >= *kvHi) {
        return 0;
    }
    return (*kvHi - *kvLo + 127) / 128;
}

// Metadata enumerates split, then head, then the linear Q block.
struct TaskIndex {
    uint32_t block, head, split;

    __aicore__ TaskIndex(uint32_t linear, uint32_t heads, uint32_t splits)
    {
        const uint32_t query = splits == 1 ? linear : linear / splits;
        block = query / heads;
        head = query % heads;
        split = linear - query * splits;
    }

    __aicore__ inline void Advance(const TaskIndex& step, uint32_t heads, uint32_t splits)
    {
        split += step.split;
        const bool nextHead = split >= splits;
        split -= nextHead ? splits : 0;
        head += step.head + nextHead;
        const bool nextBlock = head >= heads;
        head -= nextBlock ? heads : 0;
        block += step.block + nextBlock;
    }
};

struct TaskSequence {
    uint32_t nextSequence = 0;
    uint32_t firstBlock = 0;
    uint32_t endBlock = 0;
    int32_t qStart = 0;
    int32_t qLength = 0;
    int32_t kvLength = 0;

    __aicore__ inline void Advance(uint32_t block, uint32_t batch, const GlobalTensor<uint32_t>& prefix,
                                   const GlobalTensor<int32_t>& qStarts, const GlobalTensor<int32_t>& qLengths,
                                   const GlobalTensor<int32_t>& kvLengths)
    {
        if (block < endBlock) {
            return;
        }
        // Each core visits increasing task indices. The prefix starts at zero
        // and may repeat for sequences with no live query rows.
        do {
            firstBlock = endBlock;
            endBlock = prefix.GetValue(++nextSequence);
        } while (block >= endBlock && nextSequence < batch);
        const uint32_t seq = nextSequence - 1;
        qStart = qStarts.GetValue(seq);
        qLength = qLengths.GetValue(seq);
        kvLength = kvLengths.GetValue(seq);
    }
};

struct QueryTask {
    int64_t physicalStart;
    uint32_t sequence, tokenStart, firstHead, heads, kvHead, rows, qLength, kvLength;
};

template <bool Grouped>
__aicore__ inline QueryTask GetQueryTask(const TaskIndex& index, TaskSequence& sequence,
                                         const MxDecodeGrid& grid, uint32_t batch,
                                         const GlobalTensor<uint32_t>& prefix, const GlobalTensor<int32_t>& qStarts,
                                         const GlobalTensor<int32_t>& qLengths,
                                         const GlobalTensor<int32_t>& kvLengths)
{
    if constexpr (Grouped) {
        const uint32_t blocks = grid.tasksPerSequence / grid.packsPerSequence;
        const uint32_t seq = index.block / blocks;
        const uint32_t token = (index.block % blocks) * grid.tokensPerTile;
        const uint32_t kvHead = index.head / grid.packsPerKv;
        const uint32_t head = (index.head % grid.packsPerKv) * kDecodeHeadsPerPack;
        const uint32_t qLen = qLengths.GetValue(seq);
        return {static_cast<int64_t>(qStarts.GetValue(seq)) + token, seq, token, kvHead * grid.headsPerKv + head,
                min(kDecodeHeadsPerPack, grid.headsPerKv - head), kvHead,
                token < qLen ? min(grid.tokensPerTile, qLen - token) : 0U, qLen,
                static_cast<uint32_t>(kvLengths.GetValue(seq))};
    } else {
        sequence.Advance(index.block, batch, prefix, qStarts, qLengths, kvLengths);
        const uint32_t token = (index.block - sequence.firstBlock) * kQBlockRows;
        const uint32_t qLen = sequence.qLength;
        return {static_cast<int64_t>(sequence.qStart) + token, sequence.nextSequence - 1, token, index.head, 1,
                index.head / grid.headsPerKv, min(kQBlockRows, qLen - token), qLen,
                static_cast<uint32_t>(sequence.kvLength)};
    }
}

// Per-call GM geometry carried into the K/V tile loader.
struct TaskGeo {
    bool paged;
    bool tnd;
    int64_t kS0, kS1, kS2;
    int64_t vS0, vS1, vS2;
    int64_t kscS0, kscS1, kscS2;
    int64_t vscS0, vscS1, vscS2;
    int64_t pageTableS0;
    uint32_t kBlocks;
    uint32_t dim;
    uint32_t dimV;
    uint32_t kGroupsQk;
};

// Fetch K at QK issue and V at PV retirement. Both use the same logical-to-physical
// mapping. The compile-time selection loads just one operand and its scales.
template <bool VALUE>
__aicore__ inline void LoadKvTile(uint32_t l1slot, uint32_t kb, uint32_t keyRows, uint32_t seq, uint32_t kvHead,
                                  const TaskGeo& geo, const GlobalTensor<fp8_e4m3fn_t>& kGm,
                                  const GlobalTensor<fp8_e4m3fn_t>& vGm, const GlobalTensor<uint8_t>& ksGm,
                                  const GlobalTensor<uint8_t>& vsGm, const GlobalTensor<int32_t>& pageTableGm,
                                  const GlobalTensor<uint32_t>& kvPrefix, const GlobalTensor<uint32_t>& vscalePrefix)
{
    using L1 = MxL1Layout;
    const LocalTensor<fp8_e4m3fn_t> kL1(TPosition::A1, kKL1, L1::slots * kOperandSlotL1);
    const LocalTensor<fp8_e4m3fn_t> vL1(TPosition::A1, L1::value, L1::slots * kOperandSlotL1);
    const LocalTensor<fp8_e8m0_t> ksL1(TPosition::A1, L1::kScale, L1::slots * kQkScaleSlotL1);
    const LocalTensor<fp8_e8m0_t> vsL1(TPosition::A1, L1::vScale, L1::slots * kVScaleSlotL1);
    const uint32_t slotBytes = kMaxDim * 128;

    int64_t kRowBase = 0;
    int64_t vRowBase = 0;
    int64_t ksBase = 0;
    int64_t vsBase = 0;
    bool valid = true;
    if (geo.paged) {
        const int32_t page = pageTableGm.GetValue(static_cast<int64_t>(seq) * geo.pageTableS0 + kb / 128);
        if (page < 0 || static_cast<uint32_t>(page) >= geo.kBlocks) {
            valid = false;
        } else {
            const int64_t pg = page;
            kRowBase = pg * geo.kS0 + (kb % 128) * geo.kS1 + kvHead * geo.kS2;
            vRowBase = pg * geo.vS0 + (kb % 128) * geo.vS1 + kvHead * geo.vS2;
            ksBase = pg * geo.kscS0 + (kb % 128) * geo.kscS1 + kvHead * geo.kscS2;
            vsBase = pg * geo.vscS0 + ((kb % 128) / 64) * geo.vscS1 + kvHead * geo.vscS2;
        }
    } else if (geo.tnd) {
        const int64_t tok = static_cast<int64_t>(kvPrefix.GetValue(seq)) + kb;
        kRowBase = tok * geo.kS0 + kvHead * geo.kS1;
        vRowBase = tok * geo.vS0 + kvHead * geo.vS1;
        ksBase = tok * geo.kscS0 + kvHead * geo.kscS1;
        vsBase = (static_cast<int64_t>(vscalePrefix.GetValue(seq)) + kb / 64) * geo.vscS0 + kvHead * geo.vscS1;
    } else {
        const int64_t b = seq;
        kRowBase = b * geo.kS0 + kb * geo.kS1 + kvHead * geo.kS2;
        vRowBase = b * geo.vS0 + kb * geo.vS1 + kvHead * geo.vS2;
        ksBase = b * geo.kscS0 + kb * geo.kscS1 + kvHead * geo.kscS2;
        vsBase = b * geo.vscS0 + (kb / 64) * geo.vscS1 + kvHead * geo.vscS2;
    }
    if (!valid || keyRows != 128) {
        if constexpr (VALUE) {
            FillL1(L1::value + l1slot * slotBytes, slotBytes, 0);
            FillL1(L1::vScale + l1slot * kVScaleSlotL1, kVScaleSlotL1, 0x7f7f);
        } else {
            FillL1(kKL1 + l1slot * slotBytes, slotBytes, 0);
            FillL1(L1::kScale + l1slot * kQkScaleSlotL1, kQkScaleSlotL1, 0x7f7f);
        }
        PipeBarrier<PIPE_MTE2>();
    }
    if (valid) {
        const bool packed = geo.tnd && !geo.paged;
        if constexpr (VALUE) {
            CopyOperand(vL1[l1slot * slotBytes], vGm[vRowBase], keyRows, 128, packed ? geo.vS0 : geo.vS1, geo.dimV);
            CopyVScale(vsL1[l1slot * kVScaleSlotL1], vsGm[vsBase], keyRows, packed ? geo.vscS0 : geo.vscS1, geo.dimV);
        } else {
            CopyOperand(kL1[l1slot * slotBytes], kGm[kRowBase], keyRows, 128, packed ? geo.kS0 : geo.kS1, geo.dim);
            CopyQkScale(ksL1[l1slot * kQkScaleSlotL1], ksGm[ksBase], keyRows,
                        packed ? geo.kscS0 : geo.kscS1, geo.kGroupsQk);
        }
    }
}

#ifdef __DAV_CUBE__
__aicore__ inline void LoadGroupedQ(const LocalTensor<fp8_e4m3fn_t>& qL1, const LocalTensor<fp8_e8m0_t>& qsL1,
                                   const GlobalTensor<fp8_e4m3fn_t>& q, const GlobalTensor<uint8_t>& qs,
                                   const QueryTask& task, uint32_t cols, uint32_t dim,
                                   int64_t qTokenStride, int64_t qHeadStride, int64_t qsTokenStride,
                                   int64_t qsHeadStride)
{
    const uint32_t pairs = dim / 64;
    if (task.rows * task.heads != cols) {
        FillL1(kQL1, cols * dim, 0);
        FillL1(MxL1Layout::qScale, cols * pairs * 2, 0x7f7f);
        PipeBarrier<PIPE_MTE2>();
    }
    // GM is [token, head, D]. One 16-row NZ fractal per token gives the
    // Cube a continuous query dimension, including at the tail of a head group.
    const Nd2NzParams data(task.rows, task.heads, dim, qTokenStride, qHeadStride,
                           cols, 1, kDecodeHeadsPerPack * 32);
    DataCopy(qL1, q, data);
    const Dn2NzParams scale(task.rows, pairs, task.heads, qsTokenStride / 2, qsHeadStride / 2,
                           pairs, 1, kDecodeHeadsPerPack * pairs);
    DataCopy(qsL1.ReinterpretCast<half>(), qs.ReinterpretCast<half>(), scale);
}

struct CubeGroup {
    uint32_t seq, head, keyStart, keyEnd, count;
};

template <bool PV>
__aicore__ inline void RunCubeGroup(const CubeGroup& group, uint32_t phase, uint64_t& scoreIssued,
                                    const TaskGeo& geo, const GlobalTensor<fp8_e4m3fn_t>& kGm,
                                    const GlobalTensor<fp8_e4m3fn_t>& vGm, const GlobalTensor<uint8_t>& ksGm,
                                    const GlobalTensor<uint8_t>& vsGm, const GlobalTensor<int32_t>& pageTable,
                                    const GlobalTensor<uint32_t>& kvPrefix, const GlobalTensor<uint32_t>& vscalePrefix,
                                    uint32_t queryCols)
{
    using L1 = MxL1Layout;
    constexpr uint32_t operandBase = PV ? L1::value : kKL1;
    constexpr uint32_t scaleBase = PV ? L1::vScale : L1::kScale;
    constexpr uint32_t scaleStride = PV ? kVScaleSlotL1 : kQkScaleSlotL1;
    constexpr event_t inputReady = PV ? EVENT_ID2 : EVENT_ID1;
    const LocalTensor<fp8_e4m3fn_t> operand(TPosition::A1, operandBase, L1::slots * kOperandSlotL1);
    const LocalTensor<fp8_e8m0_t> scale(TPosition::A1, scaleBase, L1::slots * scaleStride);
    const LocalTensor<fp8_e4m3fn_t> prob(TPosition::A1, L1::probability, L1::pSlots * kPSlotL1);
    const LocalTensor<fp8_e8m0_t> pScale(TPosition::A1, L1::pScale, L1::pSlots * kPScaleSlotL1);
    const auto a = LocalTensor<fp8_e4m3fn_t>(TPosition::A2, PV ? kL0AV : kL0AK, kOperandSlotL1)
                       .ReinterpretCast<mx_fp8_e4m3_t>();
    const auto b = LocalTensor<fp8_e4m3fn_t>(TPosition::B2, PV ? kL0BP : kL0BQ, PV ? kPSlotL1 : kOperandSlotL1)
                       .ReinterpretCast<mx_fp8_e4m3_t>();
    const auto dmaEvent = [](uint32_t tile) __aicore__ {
        return static_cast<event_t>((PV ? EVENT_ID3 : EVENT_ID1) + (tile & 1));
    };
    const auto prefetch = [&](uint32_t tile) __aicore__ {
        const uint32_t start = group.keyStart + tile * 128;
        WaitFlag<HardEvent::MTE1_MTE2>(dmaEvent(tile));
        LoadKvTile<PV>(tile & 1, start, min(128U, group.keyEnd - start), group.seq, group.head, geo,
                       kGm, vGm, ksGm, vsGm, pageTable, kvPrefix, vscalePrefix);
        SetFlag<HardEvent::MTE2_MTE1>(dmaEvent(tile));
    };

    prefetch(0);
    for (uint32_t tile = 0; tile < group.count; ++tile) {
        const uint32_t bank = tile & 1;
        WaitFlag<HardEvent::MTE2_MTE1>(dmaEvent(tile));
        WaitFlag<HardEvent::M_MTE1>(inputReady);
        LoadMx(a, operand[bank * kOperandSlotL1], scale[bank * scaleStride],
               PV ? geo.dimV : 128, PV, PV ? 4 : geo.kGroupsQk);
        if constexpr (PV) {
            if (bank == 0) {
                WaitSubs<PIPE_MTE1>(kHalfReady + 2 * phase + tile / 2);
            }
            const uint32_t pSlot = phase * kOuterTiles + tile;
            LoadMx(b, prob[pSlot * kPSlotL1], pScale[pSlot * kPScaleSlotL1], queryCols, false, 4);
        }
        SetFlag<HardEvent::MTE1_MTE2>(dmaEvent(tile));
        SetFlag<HardEvent::MTE1_M>(inputReady);
        if (tile + 1 < group.count) {
            prefetch(tile + 1);
        }

        const uint32_t rows = PV ? geo.dimV : 128;
        const uint32_t lo = PV ? kPvL0C : (scoreIssued & 1) * kScoreSlotL0C;
        const event_t result = PV ? EVENT_ID3 : static_cast<event_t>(EVENT_ID1 + (scoreIssued & 1));
        WaitFlag<HardEvent::MTE1_M>(inputReady);
        if (!PV || tile == 0) {
            WaitFlag<HardEvent::FIX_M>(result);
        }
        MmadParams mm;
        mm.m = rows;
        mm.n = queryCols;
        mm.k = PV ? 128 : geo.dim;
        mm.unitFlag = 0;
        mm.cmatrixSource = false;
        mm.cmatrixInitVal = !PV || tile == 0;
        mm.disableGemv = true;
        Mmad(LocalTensor<float>(TPosition::CO1, lo, rows * queryCols), a, b, mm);
        SetFlag<HardEvent::M_MTE1>(inputReady);
        if (!PV || tile + 1 == group.count) {
            SetFlag<HardEvent::M_FIX>(result);
            WaitFlag<HardEvent::M_FIX>(result);
            if constexpr (PV) {
                WaitSubs<PIPE_FIX>(kPvConsumed);
                CopyCubeTileToAiv(kOuterPvUb, lo, rows, queryCols);
                SignalSubs<PIPE_FIX>(kPvReady);
            } else {
                const uint32_t scoreBank = scoreIssued % kScoreSlots;
                WaitSubs<PIPE_FIX>(kScoreFree + scoreBank);
                CopyCubeTileToAiv(kExScoreUb + scoreBank * kScoreSlotUb, lo, rows, queryCols);
                SignalSubs<PIPE_FIX>(kScoreReady + scoreBank);
                ++scoreIssued;
            }
            SetFlag<HardEvent::FIX_M>(result);
        }
    }
}

// Pair every initial credit with a final acquire, including a core assigned no work.
template <bool START>
__aicore__ inline void CubePipeCredits()
{
    for (uint32_t i = 1; i <= 4; ++i) {
        const event_t event = static_cast<event_t>(i);
        if constexpr (START) {
            SetFlag<HardEvent::MTE1_MTE2>(event);
        } else {
            WaitFlag<HardEvent::MTE1_MTE2>(event);
        }
        if (i <= 2) {
            if constexpr (START) {
                SetFlag<HardEvent::M_MTE1>(event);
            } else {
                WaitFlag<HardEvent::M_MTE1>(event);
            }
        }
        if (i <= 3) {
            if constexpr (START) {
                SetFlag<HardEvent::FIX_M>(event);
            } else {
                WaitFlag<HardEvent::FIX_M>(event);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// AIV-side helpers.
// ---------------------------------------------------------------------------
#ifdef __DAV_VEC__

// Scale and mask the QK scores before taking the local maximum. Each query
// lane has its own causal/window bounds in the partial-tile path.
template <bool RAW>
__simd_callee__ inline void MxFullScore(__ubuf__ float* src, RegTensor<float>& maximum, float scale, MaskReg& all)
{
    RegTensor<float> x;
    LoadAlign(x, src);
    if constexpr (!RAW) {
        Muls(x, x, scale, all);
        StoreAlign(src, x, all);
    }
    Max(maximum, maximum, x, all);
}

template <bool FULL, bool RAW, bool Grouped = false>
__simd_vf__ inline void MxPrepareScores(__ubuf__ float* src, __ubuf__ float* tileMax, int32_t rows,
                                        int32_t keys, int32_t lower, int32_t upper, float scale, uint32_t heads)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum, negative;
    Duplicate(negative, kMinusInf, all);
    maximum = negative;
    if constexpr (FULL) {
        RegTensor<float> m1, m2, m3;
        m1 = negative;
        m2 = negative;
        m3 = negative;
        for (uint16_t k = 0; k < 128; k += 4) {
            MxFullScore<RAW>(src + k * 64, maximum, scale, all);
            MxFullScore<RAW>(src + (k + 1) * 64, m1, scale, all);
            MxFullScore<RAW>(src + (k + 2) * 64, m2, scale, all);
            MxFullScore<RAW>(src + (k + 3) * 64, m3, scale, all);
        }
        Max(maximum, maximum, m2, all);
        Max(m1, m1, m3, all);
        Max(maximum, maximum, m1, all);
    } else {
        RegTensor<int32_t> lane, lowerBound, upperBound;
        Arange(lane, 0);
        Duplicate(lowerBound, lower, all);
        Duplicate(upperBound, upper, all);
        MaskReg valid;
        if constexpr (Grouped) {
            RegTensor<int32_t> head, headMask;
            Duplicate(headMask, static_cast<int32_t>(kDecodeHeadsPerPack - 1), all);
            And(head, lane, headMask, all);
            ShiftRights(lane, lane, static_cast<int16_t>(kDecodeHeadShift), all);
            MaskReg liveHead;
            Compares<int32_t, CMPMODE::LT>(liveHead, head, static_cast<int32_t>(heads), all);
            Compares<int32_t, CMPMODE::LT>(valid, lane, rows, all);
            And(valid, valid, liveHead, all);
        } else {
            Compares<int32_t, CMPMODE::LT>(valid, lane, rows, all);
        }
        auto* load = src;
        auto* store = src;
        for (uint16_t k = 0; k < static_cast<uint16_t>(keys); ++k) {
            RegTensor<float> score;
            MaskReg lo, hi, keep;
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(score, load, 64);
            if constexpr (!RAW) {
                Muls(score, score, scale, all);
            }
            Compare<int32_t, CMPMODE::GE>(lo, lane, lowerBound, all);
            Compare<int32_t, CMPMODE::LE>(hi, lane, upperBound, all);
            And(keep, lo, hi, all);
            And(keep, keep, valid, all);
            Select(score, score, negative, keep);
            Max(maximum, maximum, score, all);
            StoreAlign<float, PostLiteral::POST_MODE_UPDATE>(store, score, 64, all);
            Adds(lane, lane, -1, all);
        }
        auto* pad = src + keys * 64;
        for (uint16_t k = 0; k < static_cast<uint16_t>(128 - keys); ++k) {
            StoreAlign<float, PostLiteral::POST_MODE_UPDATE>(pad, negative, 64, all);
        }
    }
    if constexpr (RAW) {
        Muls(maximum, maximum, scale, all);
    }
    StoreAlign(tileMax, maximum, all);
}

__aicore__ inline int32_t ClampLaneBase(int64_t base)
{
    return static_cast<int32_t>(base < -128 ? -128 : (base > 64 ? 64 : base));
}

template <bool Grouped>
__aicore__ inline void PrepareMxScoreTile(uint32_t scoreBank, uint32_t slot, uint32_t state, uint32_t keyLo, int32_t qbase,
                                          int32_t rows, int32_t klen, int32_t qlen, int64_t windowLeft,
                                          int64_t windowRight, float scale, bool hasSoftcap, float softcap, uint32_t heads)
{
    const int32_t keys = min(128, klen - static_cast<int32_t>(keyLo));
    const int64_t bias = static_cast<int64_t>(keyLo) - klen + qlen - qbase;
    const int32_t lower = windowRight < 0 ? -128 : ClampLaneBase(bias - windowRight);
    const int32_t upper = windowLeft < 0 ? 64 : ClampLaneBase(bias + windowLeft);
    const uint32_t score = kExScoreUb + scoreBank * kScoreSlotUb;
    if (hasSoftcap) {
        for (int32_t key = 0; key < 128; ++key) {
            flex_mx_softcap(score + key * 64 * sizeof(float), 64, scale, softcap);
        }
        PipeBarrier<PIPE_V>();
        scale = 1.0f;
    }
    auto* src = reinterpret_cast<__ubuf__ float*>(score);
    auto* maximum = reinterpret_cast<__ubuf__ float*>(state + MxState::tileMax + slot * MxState::width);
    // With positive finite scale the maximum can be taken on the native QK
    // tile; full tiles need no UB writeback. Apply the same scale while packing P.
    const bool raw = scale > 0.0f && scale < kPlusInf;
    if constexpr (!Grouped) {
        if (rows == 64 && keys == 128 && lower + 127 <= 0 && upper >= 63) {
            if (raw) {
                MxPrepareScores<true, true>(src, maximum, rows, keys, lower, upper, scale, heads);
            } else {
                MxPrepareScores<true, false>(src, maximum, rows, keys, lower, upper, scale, heads);
            }
            return;
        }
    }
    if (raw) {
        MxPrepareScores<false, true, Grouped>(src, maximum, rows, keys, lower, upper, scale, heads);
    } else {
        MxPrepareScores<false, false, Grouped>(src, maximum, rows, keys, lower, upper, scale, heads);
    }
}

__simd_callee__ inline void MxHalfBasis(__ubuf__ float* maxima, uint32_t tiles, RegTensor<float>& previous,
                                        RegTensor<float>& basis, MaskReg& all)
{
    LoadAlign(basis, maxima);
    if (tiles >= 2) {
        RegTensor<float> next;
        LoadAlign(next, maxima + 64);
        Max(basis, basis, next, all);
    }
    Muls(basis, basis, 1.4426950409f, all);
    Truncate<float, RoundMode::CAST_CEIL>(basis, basis, all);
    Muls(basis, basis, 0.6931471806f, all);
    Max(basis, basis, previous, all);
}

// Repeat the same E8M0 byte for the four 32-key scale groups in a microtile.
// Cube's scale NZ uses pairs of adjacent groups in alternating 16-row blocks.
__simd_callee__ inline void MxWriteCompensation(__ubuf__ int16_t* dst, RegTensor<float>& correction, MaskReg& all)
{
    RegTensor<bfloat16_t> bf;
    RegTensor<fp8_e8m0_t> e8;
    Cast<bfloat16_t, float, mx_rne0>(bf, correction, all);
    Cast<fp8_e8m0_t, bfloat16_t, mx_e8m0>(e8, bf, all);
    RegTensor<int32_t> code, lowByte, joined;
    Duplicate(lowByte, int32_t(255), all);
    And(code, reinterpret_cast<RegTensor<int32_t>&>(e8), lowByte, all);
    ShiftLefts(joined, code, int16_t(8), all);
    Or(joined, joined, code, all);
    RegTensor<int16_t> words, pairs, unused;
    Cast<int16_t, int32_t, mx_rne0>(words, joined, all);
    DeInterleave(pairs, unused, words, words);
    uint32_t rows = 64;
    MaskReg live = UpdateMask<int16_t>(rows);
    StoreAlign<int16_t, DataCopyMode::DATA_BLOCK_COPY>(dst, pairs, 2, live);
    StoreAlign<int16_t, DataCopyMode::DATA_BLOCK_COPY>(dst + 16, pairs, 2, live);
}

template <bool FIRST_HALF>
__simd_vf__ inline void MxUpdateBasis(__ubuf__ float* state, uint32_t tiles)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    constexpr uint32_t fp = sizeof(float);
    RegTensor<float> old, first, last, zero, safe, correction, alpha;
    MaskReg empty;
    LoadAlign(old, state + MxState::maximum / fp);
    Duplicate(zero, 0.0f, all);
    if constexpr (FIRST_HALF) {
        MxHalfBasis(state + MxState::tileMax / fp, tiles, old, first, all);
        Compares<float, CMPMODE::EQ>(empty, first, kMinusInf, all);
        Select(safe, zero, first, empty);
        StoreAlign(state + MxState::firstBasis / fp, safe, all);
        if (tiles > 2) {
            // The second half needs the raw basis, including the empty-row sentinel.
            StoreAlign(state + MxState::lastBasis / fp, first, all);
            return;
        }
        last = first;
    } else {
        LoadAlign(first, state + MxState::lastBasis / fp);
        MxHalfBasis(state + MxState::tileMax / fp + 128, tiles - 2, first, last, all);
        Compares<float, CMPMODE::EQ>(empty, last, kMinusInf, all);
        Select(safe, zero, last, empty);
        StoreAlign(state + MxState::lastBasis / fp, safe, all);
        FusedExpSub(correction, first, safe, all);
        StoreAlign(state + MxState::firstCorrection / fp, correction, all);
        MxWriteCompensation(reinterpret_cast<__ubuf__ int16_t*>(state + MxState::firstPackedScale / fp),
                            correction, all);
    }
    StoreAlign(state + MxState::maximum / fp, last, all);
    FusedExpSub(alpha, old, safe, all);
    StoreAlign(state + MxState::alpha / fp, alpha, all);
}

__aicore__ inline void PackMxHalfToL1(uint32_t firstBank, uint32_t pSlot, uint32_t tiles, __ubuf__ float* basis,
                                      __ubuf__ float* sum, uint32_t sub, uint32_t cols, float scale)
{
    const uint32_t secondBank = (firstBank + 1) % kScoreSlots;
    auto* first = reinterpret_cast<__ubuf__ float*>(kExScoreUb + firstBank * kScoreSlotUb);
    auto* second = reinterpret_cast<__ubuf__ float*>(kExScoreUb + secondBank * kScoreSlotUb);
    auto* prob = reinterpret_cast<__ubuf__ uint32_t*>(kOuterProbUb);
    PipeBarrier<PIPE_V>();
    if (tiles == 2) {
        MxPackHalf<true>(first, second, prob, basis, sum, scale);
    } else {
        MxPackHalf<false>(first, second, prob, basis, sum, scale);
    }
    CrossCoreSetFlag<4, PIPE_V>(kScoreFree + firstBank);
    if (tiles == 2) {
        CrossCoreSetFlag<4, PIPE_V>(kScoreFree + secondBank);
    }
    Fence<HardEvent::V_MTE3>();
    for (uint32_t i = 0; i < tiles; ++i) {
        CopyMxProbToL1(pSlot + i, kOuterProbUb + i * kPSlot, sub, cols);
    }
}

__simd_vf__ inline void SaveMxRows(__ubuf__ float* saved, __ubuf__ float* state, bool last)
{
    constexpr uint32_t fp = sizeof(float);
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> x;
    LoadAlign(x, state + MxState::alpha / fp);
    StoreAlign(saved + SavedRows::alpha / fp, x, all);
    if (last) {
        LoadAlign(x, state + MxState::maximum / fp);
        StoreAlign(saved + SavedRows::maximum / fp, x, all);
        LoadAlign(x, state + MxState::denominator / fp);
        StoreAlign(saved + SavedRows::denominator / fp, x, all);
        LoadAlign(x, state + MxState::bad / fp);
        StoreAlign(saved + SavedRows::bad / fp, x, all);
    }
}

__simd_vf__ inline void MxUpdateDenominator(__ubuf__ float* state, bool twoHalves)
{
    constexpr uint32_t fp = sizeof(float);
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> old, sum, alpha, bad, one;
    LoadAlign(sum, state + MxState::firstSum / fp);
    if (twoHalves) {
        RegTensor<float> correction, tail;
        LoadAlign(correction, state + MxState::firstCorrection / fp);
        LoadAlign(tail, state + MxState::lastSum / fp);
        Mul(sum, sum, correction, all);
        Add(sum, sum, tail, all);
    }
    LoadAlign(old, state + MxState::denominator / fp);
    LoadAlign(alpha, state + MxState::alpha / fp);
    Mul(old, old, alpha, all);
    Add(sum, sum, old, all);
    StoreAlign(state + MxState::denominator / fp, sum, all);
    LoadAlign(bad, state + MxState::bad / fp);
    MaskReg finite;
    Compares<float, CMPMODE::LT>(finite, sum, __builtin_inff(), all);
    Duplicate(one, 1.0f, all);
    Select(bad, bad, one, finite);
    StoreAlign(state + MxState::bad / fp, bad, all);
}

// Exact split staging: the merge reads row-major FP32 partials.
__simd_vf__ inline void MxExactPartialTranspose(__ubuf__ float* dst, __ubuf__ float* acc, uint32_t dim, int32_t rows)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> lanes;
    RegTensor<uint32_t> index;
    Arange(lanes, 0);
    ShiftLefts(index, reinterpret_cast<RegTensor<uint32_t>&>(lanes), int16_t(6), all);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (int32_t row = 0; row < rows; ++row) {
        for (uint32_t col = 0; col < dim; col += 64) {
            RegTensor<float> values;
            Gather(values, acc + col * 64 + row, index, all);
            StoreAlign(dst + row * dim + col, values, all);
        }
    }
}

// Convert an empty row's -inf LSE to FA3's +inf convention.
__simd_vf__ inline void MxLseToGmStage(__ubuf__ float* lse, int32_t rows)
{
    uint32_t active = static_cast<uint32_t>(rows);
    MaskReg af = UpdateMask<float>(active);
    RegTensor<float> x, inf;
    LoadAlign(x, lse);
    Duplicate(inf, kPlusInf, af);
    MaskReg empty;
    Compares<float, CMPMODE::EQ>(empty, x, kMinusInf, af);
    Select(x, inf, x, empty);
    StoreAlign(lse, x, af);
}

// MTE3 takes one FP32 value from each 32-byte UB block. Pack both
// statistics together and encode nonfinite rows for the split merge.
template <bool Empty>
__simd_vf__ inline void PackSplitStats(__ubuf__ float* mDma, __ubuf__ float* sDma, __ubuf__ float* mSrc,
                                      __ubuf__ float* sSrc, __ubuf__ float* badSrc)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> lanes;
    RegTensor<uint32_t> offsets;
    Arange(lanes, 0);
    ShiftLefts(offsets, reinterpret_cast<RegTensor<uint32_t>&>(lanes), int16_t(3), all);
    RegTensor<float> m, s;
    if constexpr (Empty) {
        Duplicate(m, kMinusInf, all);
        Duplicate(s, 0.0f, all);
    } else {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> bad, nan;
        LoadAlign(m, mSrc);
        LoadAlign(s, sSrc);
        LoadAlign(bad, badSrc);
        Duplicate(nan, __builtin_nanf(""), all);
        MaskReg nonfinite;
        Compares<float, CMPMODE::GT>(nonfinite, bad, 0.0f, all);
        Select(m, nan, m, nonfinite);
    }
    Scatter(mDma, m, offsets, all);
    Scatter(sDma, s, offsets, all);
}

// Write a subblock's split statistics and its optional row-major partial O.
template <bool Empty>
__aicore__ inline void WriteSplitOutput(uint64_t workspace, uint64_t combineDescAddr, int64_t qstartPhys, uint32_t head,
                                        uint32_t split, uint32_t sub, int32_t valid, uint32_t dmaUb,
                                        uint32_t saved = 0, uint32_t stageUb = 0, uint32_t dim = 0)
{
    const Mxfp8CombineDescriptor combine = ReadCombine(combineDescAddr);
    const uint64_t row = qstartPhys + sub * 64;
    const uint64_t statBase = row * combine.row_max_s0 + static_cast<uint64_t>(head) * combine.row_max_s1 + split;
    GlobalTensor<float> rmGm = Bind<float>(workspace + combine.row_max_bytes);
    GlobalTensor<float> rsGm = Bind<float>(workspace + combine.row_sum_bytes);
    constexpr uint32_t statBytes = 64 * 32;
    LocalTensor<float> mDma(TPosition::VECCALC, dmaUb, statBytes / sizeof(float));
    LocalTensor<float> sDma(TPosition::VECCALC, dmaUb + statBytes, statBytes / sizeof(float));
    PackSplitStats<Empty>(reinterpret_cast<__ubuf__ float*>(dmaUb),
                          reinterpret_cast<__ubuf__ float*>(dmaUb + statBytes),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::maximum),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::denominator),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::bad));
    Fence<HardEvent::V_MTE3>();
    const DataCopyExtParams scatter(valid, 4, 0, (static_cast<int64_t>(combine.row_max_s0) - 1) * 4, 0);
    DataCopyPad(rmGm[statBase], mDma, scatter);
    DataCopyPad(rsGm[statBase], sDma, scatter);
    if constexpr (!Empty) {
        const uint64_t oBase = row * combine.partial_o_s0 + static_cast<uint64_t>(head) * combine.partial_o_s1 +
                               static_cast<uint64_t>(split) * combine.partial_o_s2;
        GlobalTensor<float> poGm = Bind<float>(workspace + combine.partial_o_bytes);
        LocalTensor<float> oSrc(TPosition::VECCALC, stageUb, 64 * dim);
        const int64_t rowGap = (static_cast<int64_t>(combine.partial_o_s0) - dim) * sizeof(float);
        DataCopyPad(poGm[oBase], oSrc, DataCopyExtParams(valid, dim * 4, 0, rowGap, 0));
    }
    Fence<HardEvent::MTE3_V>();
}

// Zero-KV / fully-masked task outputs: O=0 and LSE=+inf (FA3 empty-row
// convention) for the sub's valid rows, or neutral split partials.
__aicore__ inline void WriteEmptyOutputs(const Mxfp8FwdLaunchArgs& args, int64_t qstartPhys, uint32_t seq,
                                         uint32_t qblock, uint32_t head, uint32_t sub, int32_t valid, bool tnd,
                                         int64_t oRowStride, uint32_t dim, uint32_t qHeads, bool splitMode,
                                         uint32_t split, uint64_t combineDescAddr, uint32_t zeroUb, uint32_t dmaUb)
{
    if (valid <= 0) {
        return;
    }
    if (splitMode) {
        WriteSplitOutput<true>(args.workspace, combineDescAddr, qstartPhys, head, split, sub, valid, dmaUb);
        return;
    }
    LocalTensor<bfloat16_t> zeroSrc(TPosition::VECCALC, zeroUb, 64 * kMaxDim);
    Duplicate(zeroSrc.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), 64 * kMaxDim);
    PipeBarrier<PIPE_V>();
    const int64_t oBase = qstartPhys * oRowStride + static_cast<int64_t>(head) * dim;
    GlobalTensor<bfloat16_t> oGm = Bind<bfloat16_t>(args.out);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(oGm[oBase + sub * 64 * oRowStride], zeroSrc,
                DataCopyExtParams(valid, dim * 2, 0, (oRowStride - dim) * 2, 0));
    if (args.lse != 0) {
        const int64_t lseBase = tnd ? static_cast<int64_t>(head) * args.q_rows + qstartPhys
                                    : static_cast<int64_t>(seq) * qHeads * args.q_rows +
                                          static_cast<int64_t>(head) * args.q_rows + qblock * 128;
        GlobalTensor<float> lseGm = Bind<float>(args.lse);
        LocalTensor<float> infSrc(TPosition::VECCALC, zeroUb + 64 * kMaxDim * 2, 64);
        Duplicate(infSrc, kPlusInf, 64);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(lseGm[lseBase + sub * 64], infSrc, DataCopyExtParams(1, valid * 4, 0, 0, 0));
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

struct DecodeOutput {
    uint64_t physicalStart;
    uint32_t seq, tokenStart, head, heads, rows;
};

// Each DMA block holds one FP32 scalar, so a token's LSE can be scattered
// into the public head-major layout without a separate transpose kernel.
__simd_vf__ inline void StageDecodeLse(__ubuf__ float* dst, __ubuf__ float* src)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> lanes;
    RegTensor<uint32_t> index;
    RegTensor<float> values;
    Arange(lanes, 0);
    ShiftLefts(index, reinterpret_cast<RegTensor<uint32_t>&>(lanes), int16_t(3), all);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(values, src);
    Scatter(dst, values, index, all);
}

__aicore__ inline void WriteDecodeOutput(const Mxfp8FwdLaunchArgs& args, const DecodeOutput& group,
                                        uint32_t outUb, uint32_t lseUb, uint32_t dmaUb)
{
    using Output = bfloat16_t;
    const uint32_t dim = args.head_dim_v;
    const int64_t oRowStride = static_cast<int64_t>(args.num_heads_q) * dim;
    const uint64_t oBase = group.physicalStart * oRowStride + static_cast<uint64_t>(group.head) * dim;
    const LocalTensor<Output> src(TPosition::VECCALC, outUb, 64 * (dim + 16));
    const auto oGm = Bind<Output>(args.out);
    const LocalTensor<float> lseSrc(TPosition::VECCALC, dmaUb, 64 * 8);
    const auto lseGm = Bind<float>(args.lse);
    const uint64_t lseBase = args.layout == kLayoutTnd
        ? static_cast<uint64_t>(group.head) * args.q_rows + group.physicalStart
        : (static_cast<uint64_t>(group.seq) * args.num_heads_q + group.head) * args.q_rows + group.tokenStart;
    if (args.lse) {
        StageDecodeLse(reinterpret_cast<__ubuf__ float*>(dmaUb), reinterpret_cast<__ubuf__ float*>(lseUb));
    }
    Fence<HardEvent::V_MTE3>();
    for (uint32_t token = 0; token < group.rows; ++token) {
        DataCopyPad(oGm[oBase + token * oRowStride], src[token * kDecodeHeadsPerPack * (dim + 16)],
                    DataCopyExtParams(group.heads, dim * sizeof(Output), 1, 0, 0));
        if (args.lse) {
            DataCopyPad(lseGm[lseBase + token], lseSrc[token * kDecodeHeadsPerPack * 8],
                        DataCopyExtParams(group.heads, sizeof(float), 0, (args.q_rows - 1) * sizeof(float), 0));
        }
    }
    Fence<HardEvent::MTE3_V>();
}

template <bool Empty>
__aicore__ inline void WriteDecodeSplit(const Mxfp8FwdLaunchArgs& args, const DecodeOutput& group,
                                       uint64_t desc, uint32_t split, uint32_t dmaUb,
                                       uint32_t saved = 0, uint32_t partialUb = 0)
{
    const auto combine = ReadCombine(desc);
    const auto maxima = Bind<float>(args.workspace + combine.row_max_bytes);
    const auto sums = Bind<float>(args.workspace + combine.row_sum_bytes);
    const auto partial = Bind<float>(args.workspace + combine.partial_o_bytes);
    constexpr uint32_t statElements = 64 * 8;
    const LocalTensor<float> maxSrc(TPosition::VECCALC, dmaUb, statElements);
    const LocalTensor<float> sumSrc(TPosition::VECCALC, dmaUb + statElements * sizeof(float), statElements);
    const uint32_t dim = args.head_dim_v;
    const LocalTensor<float> oSrc(TPosition::VECCALC, partialUb, 64 * dim);
    PackSplitStats<Empty>(reinterpret_cast<__ubuf__ float*>(dmaUb),
                          reinterpret_cast<__ubuf__ float*>(dmaUb + statElements * sizeof(float)),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::maximum),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::denominator),
                          reinterpret_cast<__ubuf__ float*>(saved + SavedRows::bad));
    Fence<HardEvent::V_MTE3>();
    const DataCopyExtParams stats(group.heads, sizeof(float), 0, (combine.row_max_s1 - 1) * sizeof(float), 0);
    const DataCopyExtParams values(group.heads, dim * sizeof(float), 0, (combine.partial_o_s1 - dim) * sizeof(float), 0);
    for (uint32_t token = 0; token < group.rows; ++token) {
        const uint64_t row = group.physicalStart + token;
        const uint32_t lane = token * kDecodeHeadsPerPack;
        const uint64_t stat = row * combine.row_max_s0 + static_cast<uint64_t>(group.head) * combine.row_max_s1 + split;
        DataCopyPad(maxima[stat], maxSrc[lane * 8], stats);
        DataCopyPad(sums[stat], sumSrc[lane * 8], stats);
        if constexpr (!Empty) {
            const uint64_t offset = row * combine.partial_o_s0 +
                static_cast<uint64_t>(group.head) * combine.partial_o_s1 + static_cast<uint64_t>(split) * combine.partial_o_s2;
            DataCopyPad(partial[offset], oSrc[lane * dim], values);
        }
    }
    Fence<HardEvent::MTE3_V>();
}

// Fill a contiguous output slice across all vector sub-blocks.
template <class T>
__aicore__ inline void FillMxOutput(uint64_t address, uint64_t elements, T value, uint32_t cubeCores)
{
    constexpr uint32_t chunk = 1024;
    LocalTensor<T> tile(TPosition::VECCALC, 0, chunk);
    Duplicate(tile, value, chunk);
    Fence<HardEvent::V_MTE3>();
    auto gm = Bind<T>(address);
    const uint64_t step = static_cast<uint64_t>(cubeCores) * GetSubBlockNum() * chunk;
    for (uint64_t pos = static_cast<uint64_t>(GetBlockIdx()) * chunk; pos < elements; pos += step) {
        const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(chunk), elements - pos));
        DataCopyPad(gm[pos], tile, DataCopyExtParams(1, count * sizeof(T), 0, 0, 0));
    }
    Fence<HardEvent::MTE3_V>();
}

#endif // __DAV_VEC__

// ---------------------------------------------------------------------------
// Main forward kernel.
// ---------------------------------------------------------------------------
template <bool Grouped = false>
__aicore__ inline void FAMxForwardImpl(const Mxfp8FwdLaunchArgs& args)
{
    using L1 = MxL1Layout;
    constexpr uint32_t splitDmaUb = 0;

    const auto h = Bind<uint32_t>(args.metadata);
    if (!MxPlanMatches(args, h)) {
#ifdef __DAV_VEC__
        const uint64_t rows = static_cast<uint64_t>(args.q_total_rows) * args.num_heads_q;
        FillMxOutput<uint16_t>(args.out, rows * args.head_dim_v, 0, args.launch_cores);
        if (args.lse)
            FillMxOutput<float>(args.lse, rows, kPlusInf, args.launch_cores);
#endif
        return;
    }
    const uint32_t layout = args.layout;
    const uint32_t dim = args.head_dim;
    const uint32_t dimV = args.head_dim_v;
    const uint32_t qHeads = args.num_heads_q;
    const uint32_t kvHeads = args.num_heads_kv;
    const uint32_t batch = args.batch;
    const uint32_t kGroupsQk = dim / 32;
    const uint32_t splits = max(h.GetValue(10), 1U);
    const bool splitMode = splits > 1;
    const MxDecodeGrid grid(Grouped ? args.q_capacity : 1U, qHeads, kvHeads);
    const uint32_t queryCols = Grouped ? grid.queryCols : kQBlockRows;
    const uint32_t taskHeads = Grouped ? grid.packsPerSequence : qHeads;
    const bool softcap = args.has_softcap;
    const int64_t windowLeft = args.window_left;
    const int64_t windowRight = args.window_right;
    const float softmaxScale = args.softmax_scale;

    // The metadata producer and both readers share the fixed layout in abi.h.
    const auto qStarts = Bind<int32_t>(args.metadata + Mxfp8OffsetQStarts(batch));
    const auto qLengths = Bind<int32_t>(args.metadata + Mxfp8OffsetQLengths(batch));
#ifdef __DAV_VEC__
    if (layout == kLayoutTnd && h.GetValue(offsetof(Mxfp8MetadataHeader, has_q_padding) / 4)) {
        // Padding belongs to no attention task. Clear just those physical rows
        // using the snapshotted lengths, also when replaying a copied plan.
        const uint64_t rowWidth = static_cast<uint64_t>(qHeads) * dimV;
        for (uint32_t seq = 0; seq < batch; ++seq) {
            const uint64_t begin = qStarts.GetValue(seq) + qLengths.GetValue(seq);
            const uint64_t end = qStarts.GetValue(seq + 1);
            if (begin == end)
                continue;
            FillMxOutput<uint16_t>(args.out + begin * rowWidth * sizeof(uint16_t), (end - begin) * rowWidth, 0,
                                   args.launch_cores);
            if (args.lse) {
                for (uint32_t head = 0; head < qHeads; ++head) {
                    const uint64_t offset = static_cast<uint64_t>(head) * args.q_total_rows + begin;
                    FillMxOutput<float>(args.lse + offset * sizeof(float), end - begin, kPlusInf, args.launch_cores);
                }
            }
        }
    }
#endif
    const auto kvLengths = Bind<int32_t>(args.metadata + Mxfp8OffsetKvLengths(batch));
    const auto qblockPrefix = Bind<uint32_t>(args.metadata + Mxfp8OffsetQblockPrefix(batch));
    const auto vscalePrefix = Bind<uint32_t>(args.metadata + Mxfp8OffsetVscalePrefix(batch));
    const auto kvPrefix = Bind<uint32_t>(args.metadata + Mxfp8OffsetKvPrefix(batch));

    const auto qGm = Bind<fp8_e4m3fn_t>(args.q);
    const auto kGm = Bind<fp8_e4m3fn_t>(args.k);
    const auto vGm = Bind<fp8_e4m3fn_t>(args.v);
    const auto qsGm = Bind<uint8_t>(args.q_scale);
    const auto ksGm = Bind<uint8_t>(args.k_scale);
    const auto vsGm = Bind<uint8_t>(args.v_scale);
    const auto pageTableGm = Bind<int32_t>(args.page_table);

    const bool tnd = layout == kLayoutTnd;
    const bool paged = args.page_size != 0;

    const int64_t qS0 = args.q_s0;
    const int64_t qS1 = args.q_s1;
    const int64_t qS2 = args.q_s2;
    const int64_t qscS0 = args.qscale_s0;
    const int64_t qscS1 = args.qscale_s1;
    const int64_t qscS2 = args.qscale_s2;
    const int64_t oRowStride = static_cast<int64_t>(qHeads) * dimV;
    const uint64_t splitDescAddr = args.metadata + Mxfp8OffsetSplits(batch);
    const uint64_t combineDescAddr = args.metadata + Mxfp8OffsetCombine(batch, args.split_capacity);

    const uint64_t totalTasks = Grouped ? static_cast<uint64_t>(batch) * grid.tasksPerSequence * splits : h.GetValue(26);

    TaskGeo geo;
    geo.paged = paged;
    geo.tnd = tnd;
    geo.kS0 = args.k_s0;
    geo.kS1 = args.k_s1;
    geo.kS2 = args.k_s2;
    geo.vS0 = args.v_s0;
    geo.vS1 = args.v_s1;
    geo.vS2 = args.v_s2;
    geo.kscS0 = args.kscale_s0;
    geo.kscS1 = args.kscale_s1;
    geo.kscS2 = args.kscale_s2;
    geo.vscS0 = args.vscale_s0;
    geo.vscS1 = args.vscale_s1;
    geo.vscS2 = args.vscale_s2;
    geo.pageTableS0 = args.page_table_s0;
    geo.kBlocks = args.k_blocks;
    geo.dim = dim;
    geo.dimV = dimV;
    geo.kGroupsQk = kGroupsQk;

#ifdef __DAV_CUBE__
    // -----------------------------------------------------------------------
    // Cube side.
    // -----------------------------------------------------------------------
    const uint32_t core = GetBlockIdx();
    const LocalTensor<fp8_e4m3fn_t> qL1(TPosition::A1, kQL1, kMaxDim * 128);
    const LocalTensor<fp8_e8m0_t> qsL1(TPosition::A1, L1::qScale, kQkScaleSlotL1);
    const auto qL0 = LocalTensor<fp8_e4m3fn_t>(TPosition::B2, kL0BQ, kOperandSlotL1).ReinterpretCast<mx_fp8_e4m3_t>();
    CubeGroup pending[kPhases];
    uint64_t issued = 0, retired = 0, scoreIssued = 0;
    CubePipeCredits<true>();
    const auto retire = [&]() __aicore__ {
        const uint32_t phase = retired % kPhases;
        RunCubeGroup<true>(pending[phase], phase, scoreIssued, geo, kGm, vGm, ksGm, vsGm,
                           pageTableGm, kvPrefix, vscalePrefix, queryCols);
        ++retired;
    };
    TaskSequence sequence;
    const TaskIndex step(args.launch_cores, taskHeads, splits);
    TaskIndex index(core, taskHeads, splits);
    for (uint64_t task = core; task < totalTasks; task += args.launch_cores, index.Advance(step, taskHeads, splits)) {
        const auto q = GetQueryTask<Grouped>(index, sequence, grid, batch, qblockPrefix, qStarts, qLengths, kvLengths);
        if (q.rows == 0) {
            continue;
        }

        // KV tile range for this (task, split); same arithmetic as the AIV side.
        const uint32_t tKv = (q.kvLength + 127) / 128;
        uint32_t kvLo = 0;
        uint32_t kvHi = 0;
        // Keep the original KV block boundaries for all tokens of a short query.
        const uint32_t tileCount = TaskKvRange(Grouped ? 0 : q.tokenStart, Grouped ? q.qLength : q.rows,
                                               q.qLength, q.kvLength, windowLeft, windowRight, splitMode,
                                               index.split, splits, tKv, splitDescAddr, &kvLo, &kvHi);

        if (tileCount == 0) {
            continue;
        }

        // Q load (once per task), with tail padding.
        const int64_t head = q.firstHead;
        const int64_t qRow = tnd ? q.physicalStart * qS0 + head * qS1
            : static_cast<int64_t>(q.sequence) * qS0 + q.tokenStart * qS1 + head * qS2;
        const int64_t qsRow = tnd ? q.physicalStart * qscS0 + head * qscS1
            : static_cast<int64_t>(q.sequence) * qscS0 + q.tokenStart * qscS1 + head * qscS2;
        Fence<HardEvent::MTE1_MTE2>(); // Previous task's Q has left L1.
        if constexpr (Grouped) {
            LoadGroupedQ(qL1, qsL1, qGm[qRow], qsGm[qsRow], q, queryCols, dim,
                         tnd ? qS0 : qS1, tnd ? qS1 : qS2, tnd ? qscS0 : qscS1, tnd ? qscS1 : qscS2);
        } else {
            if (q.rows != kQBlockRows) {
                FillL1(kQL1, kMaxDim * 128, 0);
                FillL1(L1::qScale, kQkScaleSlotL1, 0x7f7f);
                PipeBarrier<PIPE_MTE2>();
            }
            CopyOperand(qL1, qGm[qRow], q.rows, 128, tnd ? qS0 : qS1, dim);
            CopyQkScale(qsL1, qsGm[qsRow], q.rows, tnd ? qscS0 : qscS1, kGroupsQk);
        }
        Fence<HardEvent::MTE2_MTE1>();
        Fence<HardEvent::M_MTE1>(); // Prior QK must finish reading the resident Q.
        LoadMx(qL0, qL1, qsL1, queryCols, false, kGroupsQk);

        for (uint32_t outer = 0; outer < tileCount; outer += kOuterTiles) {
            const uint32_t phase = issued % kPhases;
            pending[phase] = {q.sequence, q.kvHead, kvLo + outer * 128, kvHi, min(kOuterTiles, tileCount - outer)};
            RunCubeGroup<false>(pending[phase], phase, scoreIssued, geo, kGm, vGm, ksGm, vsGm,
                                pageTableGm, kvPrefix, vscalePrefix, queryCols);
            ++issued;
            if (issued - retired > kPrelaunch) {
                retire();
            }
        }
    }
    while (retired != issued) {
        retire();
    }
    for (uint32_t i = 0; i < kScoreSlots; ++i) {
        WaitSubs<PIPE_FIX>(kScoreFree + i);
    }
    WaitSubs<PIPE_FIX>(kPvConsumed);
    CubePipeCredits<false>();
#endif

#ifdef __DAV_VEC__
    // -----------------------------------------------------------------------
    // Vector side (two AIVs per block, each with up to 64 query columns).
    // -----------------------------------------------------------------------
    const uint32_t blockIdx = GetBlockIdx() / GetSubBlockNum();
    const uint32_t sub = GetSubBlockIdx();
    const uint32_t columnsPerSub = queryCols / 2;
    const uint32_t subTokens = Grouped ? columnsPerSub / kDecodeHeadsPerPack : columnsPerSub;
    const uint32_t subStart = sub * subTokens;

    const uint32_t valueTileBytes = dimV * 64 * sizeof(float);
    const float packScale = !softcap && softmaxScale > 0.0f && softmaxScale < kPlusInf ? softmaxScale : 1.0f;
    constexpr uint32_t pvUb = kOuterPvUb;
    const uint32_t accUb = pvUb + valueTileBytes;
    const uint32_t stateUb = accUb + valueTileBytes;
    const uint32_t historyUb = stateUb + MxState::size;
    const uint32_t outUb = historyUb + kPhases * SavedRows::size;
    const uint32_t lseUb = stateUb + MxState::lse;
    auto* state = reinterpret_cast<__ubuf__ float*>(stateUb);

    struct OutputGroup {
        DecodeOutput output;
        uint32_t split;
        bool first, last;
    };
    OutputGroup pending[kPhases];
    uint64_t issued = 0, retired = 0, scoreIssued = 0;
    for (uint32_t i = 0; i < kScoreSlots; ++i) {
        CrossCoreSetFlag<4, PIPE_V>(kScoreFree + i);
    }
    CrossCoreSetFlag<4, PIPE_V>(kPvConsumed);
    const auto retire = [&]() __aicore__ {
        const uint32_t phase = retired++ % kPhases;
        const auto& group = pending[phase];
        const uint32_t saved = historyUb + phase * SavedRows::size;
        const uint32_t alphaUb = saved + SavedRows::alpha;
        const bool firstPv = group.first, last = group.last;
        const auto& output = group.output;
        const uint32_t validRows = output.rows;
        CrossCoreWaitFlag<4, PIPE_V>(kPvReady);
        if (validRows == 0) {
            CrossCoreSetFlag<4, PIPE_V>(kPvConsumed);
            return;
        }
        if (!last || splitMode) {
            flex_mx_exact_accumulate(accUb, pvUb, alphaUb, dimV, firstPv ? 1 : 0);
        }
        if (last && splitMode) {
            const uint32_t rows = Grouped ? validRows * kDecodeHeadsPerPack : validRows;
            MxExactPartialTranspose(reinterpret_cast<__ubuf__ float*>(pvUb), reinterpret_cast<__ubuf__ float*>(accUb),
                                    dimV, rows);
            if constexpr (Grouped) {
                WriteDecodeSplit<false>(args, output, combineDescAddr, group.split, splitDmaUb, saved, pvUb);
            } else {
                WriteSplitOutput<false>(args.workspace, combineDescAddr, output.physicalStart, output.head,
                                        group.split, 0, validRows, splitDmaUb, saved, pvUb, dimV);
            }
        } else if (last) {
            flex_mx_exact_finish_d(accUb, pvUb, alphaUb, saved + SavedRows::maximum, saved + SavedRows::denominator,
                                   saved + SavedRows::bad, outUb, lseUb, dimV, firstPv ? 1 : 0);
            if constexpr (Grouped) {
                if (args.lse) {
                    MxLseToGmStage(reinterpret_cast<__ubuf__ float*>(lseUb), validRows * kDecodeHeadsPerPack);
                }
                WriteDecodeOutput(args, output, outUb, lseUb, splitDmaUb);
            } else {
                MxLseToGmStage(reinterpret_cast<__ubuf__ float*>(lseUb), validRows);
                const int64_t lseBase = tnd ? static_cast<int64_t>(output.head) * args.q_rows + output.physicalStart
                    : (static_cast<int64_t>(output.seq) * qHeads + output.head) * args.q_rows + output.tokenStart;
                if (args.lse != 0) {
                    GlobalTensor<float> lseGm = Bind<float>(args.lse);
                    LocalTensor<float> lseSrc(TPosition::VECCALC, lseUb, 64);
                    Fence<HardEvent::V_MTE3>();
                    DataCopyPad(lseGm[lseBase], lseSrc, DataCopyExtParams(1, validRows * 4, 0, 0, 0));
                }
                const int64_t oBase = output.physicalStart * oRowStride + static_cast<int64_t>(output.head) * dimV;
                Fence<HardEvent::V_MTE3>();
                LocalTensor<bfloat16_t> src(TPosition::VECCALC, outUb, 64 * (dimV + 16));
                auto oGm = Bind<bfloat16_t>(args.out);
                if (dimV == 128) {
                    oGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
                DataCopyPad(oGm[oBase], src, DataCopyExtParams(validRows, dimV * 2, 1, (oRowStride - dimV) * 2, 0));
                Fence<HardEvent::MTE3_V>();
            }
        }
        CrossCoreSetFlag<4, PIPE_V>(kPvConsumed);
    };

    TaskSequence sequence;
    const TaskIndex step(args.launch_cores, taskHeads, splits);
    TaskIndex index(blockIdx, taskHeads, splits);
    for (uint64_t task = blockIdx; task < totalTasks;
         task += args.launch_cores, index.Advance(step, taskHeads, splits)) {
        const auto q = GetQueryTask<Grouped>(index, sequence, grid, batch, qblockPrefix, qStarts, qLengths, kvLengths);
        if (q.rows == 0) {
            continue;
        }
        const DecodeOutput output{static_cast<uint64_t>(q.physicalStart) + subStart, q.sequence,
            q.tokenStart + subStart, q.firstHead, q.heads, subStart < q.rows ? min(subTokens, q.rows - subStart) : 0U};

        const uint32_t tKv = (q.kvLength + 127) / 128;
        uint32_t kvLo = 0;
        uint32_t kvHi = 0;
        const uint32_t tileCount = TaskKvRange(Grouped ? 0 : q.tokenStart, Grouped ? q.qLength : q.rows,
                                               q.qLength, q.kvLength, windowLeft, windowRight, splitMode,
                                               index.split, splits, tKv, splitDescAddr, &kvLo, &kvHi);
        if (tileCount == 0) {
            if constexpr (Grouped) {
                if (output.rows != 0) {
                    if (splitMode) {
                        WriteDecodeSplit<true>(args, output, combineDescAddr, index.split, splitDmaUb);
                    } else {
                        Duplicate(LocalTensor<uint16_t>(TPosition::VECCALC, outUb, 64 * (kMaxDim + 16)),
                                  uint16_t(0), 64 * (dimV + 16));
                        if (args.lse) {
                            Duplicate(LocalTensor<float>(TPosition::VECCALC, lseUb, 64), kPlusInf, 64);
                        }
                        PipeBarrier<PIPE_V>();
                        WriteDecodeOutput(args, output, outUb, lseUb, splitDmaUb);
                    }
                }
            } else {
                WriteEmptyOutputs(args, q.physicalStart, q.sequence, q.tokenStart / kQBlockRows, q.firstHead, sub,
                                  output.rows, tnd, oRowStride, dimV, qHeads, splitMode, index.split,
                                  combineDescAddr, outUb, splitDmaUb);
            }
            continue;
        }
        Duplicate(LocalTensor<float>(TPosition::VECCALC, stateUb + MxState::maximum, 64), kMinusInf, 64);
        Duplicate(LocalTensor<float>(TPosition::VECCALC, stateUb + MxState::denominator, 64), 0.0f, 64);
        Duplicate(LocalTensor<float>(TPosition::VECCALC, stateUb + MxState::bad, 64), 0.0f, 64);
        Duplicate(LocalTensor<uint16_t>(TPosition::VECCALC, stateUb + MxState::unitPackedScale, 128),
                  uint16_t(0x7f7f), 128);
        PipeBarrier<PIPE_V>();
        for (uint32_t outer = 0; outer < tileCount; outer += kOuterTiles) {
            const uint32_t count = min(kOuterTiles, tileCount - outer);
            const uint32_t phase = issued % kPhases;
            const uint32_t pSlot = phase * kOuterTiles;
            const bool last = outer + count == tileCount;
            pending[phase] = {output, index.split, outer == 0, last};
            const auto collectHalf = [&](uint32_t first, uint32_t length) __aicore__ {
                for (uint32_t i = 0; i < length; ++i) {
                    const uint32_t slot = first + i;
                    const uint32_t bank = (scoreIssued + slot) % kScoreSlots;
                    CrossCoreWaitFlag<4, PIPE_V>(kScoreReady + bank);
                    PrepareMxScoreTile<Grouped>(bank, slot, stateUb, kvLo + (outer + slot) * 128, output.tokenStart,
                                                output.rows, q.kvLength, q.qLength, windowLeft, windowRight,
                                                softmaxScale, softcap, args.softcap, output.heads);
                }
                PipeBarrier<PIPE_V>();
            };
            const uint32_t firstCount = min(2U, count);
            collectHalf(0, firstCount);
            MxUpdateBasis<true>(state, count);
            PackMxHalfToL1(scoreIssued % kScoreSlots, pSlot, firstCount, state + MxState::firstBasis / sizeof(float),
                           state + MxState::firstSum / sizeof(float), sub, columnsPerSub, packScale);
            if (count > 2) {
                // The second row maximum determines the first half's compensation.
                const uint32_t secondCount = count - 2;
                collectHalf(2, secondCount);
                MxUpdateBasis<false>(state, count);
                PublishMxScales(pSlot, firstCount, stateUb + MxState::firstPackedScale, sub, columnsPerSub);
                CrossCoreSetFlag<4, PIPE_MTE3>(kHalfReady + 2 * phase);
                Fence<HardEvent::MTE3_V>(); // Both halves share the UB P scratch.
                PackMxHalfToL1((scoreIssued + 2) % kScoreSlots, pSlot + 2, secondCount,
                               state + MxState::lastBasis / sizeof(float), state + MxState::lastSum / sizeof(float),
                               sub, columnsPerSub, packScale);
                PublishMxScales(pSlot + 2, secondCount, stateUb + MxState::unitPackedScale, sub, columnsPerSub);
                CrossCoreSetFlag<4, PIPE_MTE3>(kHalfReady + 2 * phase + 1);
            } else {
                PublishMxScales(pSlot, firstCount, stateUb + MxState::unitPackedScale, sub, columnsPerSub);
                CrossCoreSetFlag<4, PIPE_MTE3>(kHalfReady + 2 * phase);
            }
            Fence<HardEvent::MTE3_V>();
            MxUpdateDenominator(state, count > 2);
            PipeBarrier<PIPE_V>();
            SaveMxRows(reinterpret_cast<__ubuf__ float*>(historyUb + phase * SavedRows::size), state, last);
            scoreIssued += count;
            ++issued;
            if (issued - retired > kPrelaunch) {
                retire();
            }
        }
    }
    while (retired != issued) {
        retire();
    }
#endif
}

__global__ __aicore__ __mix__(1, 2) void FAMxForward(Mxfp8FwdLaunchArgs args)
{
    FAMxForwardImpl(args);
}

__global__ __aicore__ __mix__(1, 2) void FAMxForwardGroupedDecode(Mxfp8FwdLaunchArgs args)
{
    FAMxForwardImpl<true>(args);
}

} // namespace kernel
} // namespace fa_mxfp8

#ifdef FA3_HAS_FIA_MX_LAYOUT
#include "fusion_layout.hpp"
namespace fa_mxfp8::kernel {

__global__ __aicore__ __mix__(1, 2) void FAMxForwardFusionLayout(Mxfp8FwdLaunchArgs args)
{
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
    if (!fusion_layout::LivePlanSupported(args)) {
        FAMxForwardImpl(args);
        return;
    }
    if (args.fia_kv_layout == 2) {
        if (args.causal) {
            fusion_layout::Run<2, true>(args);
        } else {
            fusion_layout::Run<2, false>(args);
        }
    } else if (args.page_size) {
        if (args.causal) {
            fusion_layout::Run<1, true>(args);
        } else {
            fusion_layout::Run<1, false>(args);
        }
    } else if (args.causal) {
        fusion_layout::Run<0, true>(args);
    } else {
        fusion_layout::Run<0, false>(args);
    }
#endif
}
} // namespace fa_mxfp8::kernel
#endif

#undef MX_READ_FIELD

bool fa_mxfp8::mxfp8_has_fusion_layout()
{
#ifdef FA3_HAS_FIA_MX_LAYOUT
    return true;
#else
    return false;
#endif
}

void fa_mxfp8::mxfp8_launch_forward(aclrtStream stream, uint32_t cores, const Mxfp8FwdLaunchArgs& args, bool pairedQueryHeads)
{
    // The public modes share the same 512-key FIA probability convention.
#ifdef FA3_HAS_FIA_MX_LAYOUT
    if (pairedQueryHeads && kernel::fusion_layout::Supports(args)) {
        auto fusionArgs = args;
        fusionArgs.fia_kv_layout = kernel::fusion_layout::HeadMajorPages(args) ? 2 : (args.page_size ? 1 : 0);
        kernel::FAMxForwardFusionLayout<<<cores, nullptr, stream>>>(fusionArgs);
    } else
#endif
    if (MxGroupedDecode(args.head_dim, args.q_capacity, args.num_heads_q, args.num_heads_kv)) {
        kernel::FAMxForwardGroupedDecode<<<cores, nullptr, stream>>>(args);
    } else {
        kernel::FAMxForward<<<cores, nullptr, stream>>>(args);
    }
    // Merge launch is selected statically. Forced
    // splits always merge; auto split can only be effective for decode-shaped
    // Q; ordinary long auto Prefill launches no merge kernel at all. The
    // merge kernel itself re-checks the plan and idles when it says no merge.
    if (fa_mxfp8::kernel::MergeLaunchNeeded(args)) {
        fa_mxfp8::kernel::FAMxMerge<<<args.block_dim, nullptr, stream>>>(args);
    }
}

void fa_mxfp8::mxfp8_launch_metadata(aclrtStream stream, Mxfp8MetadataArgs& args)
{
    ComputeMxfp8Metadata<<<1, nullptr, stream>>>(&args, sizeof(args));
}
