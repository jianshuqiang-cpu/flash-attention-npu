// Copyright (c) 2026, Minghua Shen.
// Portions Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Split-merge reducer for the native MXFP8 forward on Ascend 950 (NpuArch 3510).
// Design (correctness-first, bounded UB for ANY num_splits <= block_dim):
//   - no all-splits staging: two passes stream one split at a time
//     (pass 1: row max + NaN-or; pass 2: weights, weighted sum and the
//     unnormalized numerator), fixed UB footprint independent of num_splits;
//   - O tiles travel row-major [rows][dim] (32B-aligned DataCopyPad with byte
//     strides); per-row weights are broadcast with DIST_BRC_B32;
//   - all-empty row -> O = 0, LSE = +inf (FA3); any m_s NaN (exact-path
//     invalid row) -> O = LSE = NaN; neutral empty splits (m=-inf, l=0) are
//     gated by l_s > 0 and their (possibly uninitialized) O bytes are never
//     consumed;
//   - output addresses assume the host-allocated CONTIGUOUS logical layout:
//     O TND/BSND row stride Hq*Dv (BSND batch stride S*Hq*Dv),
//     LSE TND [Hq, q_rows] / BSND [B, Hq, S]. Input Q strides are never used.
//   - task = worker; task < grid; task += workers with
//     worker = blockIdx*2 + subBlockIdx covers every (qblock, head) task
//     exactly once for any combine_cores <= block_dim (the AICPU caps it);
//     AIV sub handles rows [64*sub, min(64, rows-64*sub)).

#ifndef FLASH_ATTN_MXFP8_950_CSRC_SPLIT_MERGE_HPP
#define FLASH_ATTN_MXFP8_950_CSRC_SPLIT_MERGE_HPP

#include <cstddef>
#include <cstdint>

#include "abi.h"
#include "kernel_operator.h"

using namespace AscendC;
using namespace AscendC::Reg;

namespace fa_mxfp8 {
namespace kernel {

// ---------------------------------------------------------------------------
// Only schedules with multiple split slots can need the merge kernel.
// ---------------------------------------------------------------------------
inline bool MergeLaunchNeeded(const Mxfp8FwdLaunchArgs& args)
{
    return args.split_capacity > 1;
}

// ---------------------------------------------------------------------------
// Compile-time UB layout (per AIV, D192 worst case; independent of num_splits).
// Total 128,256 B per AIV.
//
// Slot roles per phase:
//   pass 1 : kMxMsUb = per-split m_s (gather target), kMxSumUb = running max,
//            kMxBadUb = NaN-or.
//   between: running max is moved kMxSumUb -> kMxBasisUb; kMxSumUb reset to 0
//            (weighted sum), kMxNumUb zeroed.
//   pass 2 : kMxMsUb/kMxLsUb = per-split m_s/l_s, kMxWsUb = per-split weights,
//            kMxSumUb = weighted sum, kMxNumUb = numerator, kMxBasisUb = final max.
//   finish : reads max(kMxBasisUb)/sum/bad, writes the safe denominator into kMxBasisUb,
//            LSE into kMxLseUb, packed bf16 O into kMxOutUb.
// ---------------------------------------------------------------------------
constexpr uint32_t kMergeDimMax = 192;
constexpr uint32_t kMergeRows = 64;
constexpr uint32_t kMxStatBlockBytes = 32;
constexpr uint32_t kMxStatSplits = kMxStatBlockBytes / sizeof(float);
constexpr uint32_t kMxStatTileBytes = kMergeRows * kMxStatBlockBytes;
constexpr uint32_t kMxMsUb = 0;                         // DMA staging for m_s
constexpr uint32_t kMxLsUb = kMxMsUb + kMxStatTileBytes; // DMA staging for l_s
constexpr uint32_t kMxWsUb = kMxLsUb + kMxStatTileBytes; // 64 fp32 per-split weights
constexpr uint32_t kMxSumUb = kMxWsUb + 256;  // 64 fp32 running max / weighted sum
constexpr uint32_t kMxBadUb = kMxSumUb + 256; // 64 fp32 NaN-or accumulator
constexpr uint32_t kMxBasisUb = kMxBadUb + 256; // 64 fp32 final max, later denominator
constexpr uint32_t kMxLseUb = kMxBasisUb + 256; // 64 fp32 LSE result
constexpr uint32_t kMxNumUb = kMxLseUb + 256; // [rows][dim] fp32 numerator
constexpr uint32_t kMxOTileUb = kMxNumUb + kMergeRows * kMergeDimMax * 4;
constexpr uint32_t kMxOutUb = kMxOTileUb + kMergeRows * kMergeDimMax * 4; // [rows][dim] bf16
constexpr uint32_t kMergeUbBytes = kMxOutUb + kMergeRows * kMergeDimMax * 2;
static_assert(kMergeUbBytes <= 253952, "merge UB layout exceeds the AIV UB budget");

constexpr float kMxMinusInfF = -__builtin_inff();
constexpr float kMxPlusInfF = __builtin_inff();

namespace {

template <class T>
__aicore__ inline GlobalTensor<T> MxBind(uint64_t address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    return tensor;
}

template <HardEvent Event>
__aicore__ inline void MxFence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

} // namespace

#ifdef __DAV_VEC__

// ---------------------------------------------------------------------------
// AIV vector helpers.
// All helpers use the fixed compile-time UB slots above.
// ---------------------------------------------------------------------------

// Initialize per-task state: running max = -inf, bad-or = 0.
__simd_vf__ inline void MxMergeInitState()
{
    MaskReg mf = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> minusInf, zero;
    Duplicate(minusInf, kMxMinusInfF, mf);
    Duplicate(zero, 0.0f, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxSumUb), minusInf, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxBadUb), zero, mf);
}

// Move the pass-1 maximum out of kMxSumUb into kMxBasisUb, then reset kMxSumUb
// (weighted sum) and the numerator to zero.
__simd_vf__ inline void MxMergeResetForPass2(uint32_t dim)
{
    MaskReg mf = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> m, zero;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(m, reinterpret_cast<__ubuf__ float*>(kMxSumUb));
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxBasisUb), m, mf);
    Duplicate(zero, 0.0f, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxSumUb), zero, mf);
    for (uint32_t i = 0; i < kMergeRows * dim; i += 64) {
        StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxNumUb) + i, zero, mf);
    }
}

__simd_callee__ inline void MxStatOffsets(RegTensor<uint32_t>& offsets, MaskReg& mask)
{
    RegTensor<int32_t> lanes;
    Arange(lanes, 0);
    ShiftLefts(offsets, reinterpret_cast<RegTensor<uint32_t>&>(lanes), int16_t(3), mask);
}

// Pass-1 update: max = max(max, m_s); bad |= (m_s != m_s) (NaN detection).
__simd_vf__ inline void MxMergeMaxUpdate(uint32_t rows, uint32_t splitInBlock)
{
    MaskReg mf = CreateMask<float, MaskPattern::ALL>();
    MaskReg valid = UpdateMask<float>(rows);
    RegTensor<float> m, ms, bad, bad1, zero, one;
    RegTensor<uint32_t> offsets;
    MxStatOffsets(offsets, valid);
    Gather(ms, reinterpret_cast<__ubuf__ float*>(kMxMsUb) + splitInBlock, offsets, valid);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(m, reinterpret_cast<__ubuf__ float*>(kMxSumUb));
    Max(m, m, ms, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxSumUb), m, mf);
    Duplicate(zero, 0.0f, mf);
    Duplicate(one, 1.0f, mf);
    MaskReg selfNe;
    Compare<float, CMPMODE::NE>(selfNe, ms, ms, mf); // true only for NaN lanes
    Select(bad1, one, zero, selfNe);
    LoadAlign(bad, reinterpret_cast<__ubuf__ float*>(kMxBadUb));
    Add(bad, bad, bad1, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxBadUb), bad, mf);
}

// Pass-2 update: w = (l_s > 0) ? exp(m_s - m) : 0 with m the FINAL maximum
// (kMxBasisUb); sum += l_s * w; num[r][d] += oTile[r][d] * w[r] (per-row
// DIST_BRC_B32 broadcasts over the row-major [rows][dim] O tile).
__simd_vf__ inline void MxMergeAccum(uint32_t rows, uint32_t dim, uint32_t splitInBlock)
{
    MaskReg mf = CreateMask<float, MaskPattern::ALL>();
    uint32_t active = rows;
    MaskReg valid = UpdateMask<float>(active);
    RegTensor<float> m, ms, ls, w, d, lw, sum, zero;
    RegTensor<uint32_t> offsets;
    MxStatOffsets(offsets, valid);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(m, reinterpret_cast<__ubuf__ float*>(kMxBasisUb));
    Gather(ms, reinterpret_cast<__ubuf__ float*>(kMxMsUb) + splitInBlock, offsets, valid);
    Gather(ls, reinterpret_cast<__ubuf__ float*>(kMxLsUb) + splitInBlock, offsets, valid);
    Sub(d, ms, m, mf);
    Exp(w, d, mf);
    Duplicate(zero, 0.0f, mf);
    MaskReg has;
    Compares<float, CMPMODE::GT>(has, ls, 0.0f, mf);
    Select(w, w, zero, has);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxWsUb), w, mf);
    Mul(lw, ls, w, mf);
    LoadAlign(sum, reinterpret_cast<__ubuf__ float*>(kMxSumUb));
    Add(sum, sum, lw, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxSumUb), sum, mf);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        RegTensor<float> wr;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(wr, reinterpret_cast<__ubuf__ float*>(kMxWsUb) + r);
        MaskReg hasWeight;
        Compares<float, CMPMODE::GT>(hasWeight, wr, 0.0f, mf);
        for (uint32_t cb = 0; cb < dim; cb += 64) {
            RegTensor<float> o, n;
            LoadAlign(o, reinterpret_cast<__ubuf__ float*>(kMxOTileUb) + r * dim + cb);
            Select(o, o, zero, hasWeight);
            Mul(o, o, wr, mf);
            LoadAlign(n, reinterpret_cast<__ubuf__ float*>(kMxNumUb) + r * dim + cb);
            Add(n, n, o, mf);
            StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxNumUb) + r * dim + cb, n, mf);
        }
    }
}

// Finish: den = max(sum, 1e-30); LSE = m + ln(den) with
// all-empty -> +inf and bad -> NaN; then per row normalize the numerator,
// pack bf16 (DIST_PACK_B32) and leave O/LSE in the fixed UB slots.
__simd_vf__ inline void MxMergeFinish(uint32_t rows, uint32_t dim)
{
    MaskReg mf = CreateMask<float, MaskPattern::ALL>();
    constexpr static LnSpecificMode kMergeLn{MaskMergeMode::ZEROING, LnAlgo::PRECISION_1ULP_FTZ_TRUE};
    constexpr static CastTrait kMergeBfCast{RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_ROUND};
    RegTensor<float> m, sum, bad, den, lse, inf, nan, zero;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(m, reinterpret_cast<__ubuf__ float*>(kMxBasisUb)); // final max
    LoadAlign(sum, reinterpret_cast<__ubuf__ float*>(kMxSumUb));
    LoadAlign(bad, reinterpret_cast<__ubuf__ float*>(kMxBadUb));
    Maxs(den, sum, 1e-30f, mf);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxBasisUb), den, mf); // reuse slot for the denominator
    Ln<float, &kMergeLn>(lse, den, mf);
    Add(lse, lse, m, mf);
    MaskReg nonempty, isBad;
    Compares<float, CMPMODE::GT>(nonempty, sum, 0.0f, mf);
    Duplicate(inf, kMxPlusInfF, mf);
    Select(lse, lse, inf, nonempty);
    Compares<float, CMPMODE::GT>(isBad, bad, 0.0f, mf);
    Duplicate(nan, __builtin_nanf(""), mf);
    Select(lse, nan, lse, isBad);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(kMxLseUb), lse, mf);
    Duplicate(zero, 0.0f, mf);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        RegTensor<float> denr, sumr, badr;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(denr, reinterpret_cast<__ubuf__ float*>(kMxBasisUb) + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(sumr, reinterpret_cast<__ubuf__ float*>(kMxSumUb) + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(badr, reinterpret_cast<__ubuf__ float*>(kMxBadUb) + r);
        MaskReg nonemptyR, isBadR;
        Compares<float, CMPMODE::GT>(nonemptyR, sumr, 0.0f, mf);
        Compares<float, CMPMODE::GT>(isBadR, badr, 0.0f, mf);
        for (uint32_t cb = 0; cb < dim; cb += 64) {
            RegTensor<float> cur;
            RegTensor<bfloat16_t> bf;
            LoadAlign(cur, reinterpret_cast<__ubuf__ float*>(kMxNumUb) + r * dim + cb);
            Div(cur, cur, denr, mf);
            Select(cur, cur, zero, nonemptyR);
            Select(cur, nan, cur, isBadR);
            Cast<bfloat16_t, float, kMergeBfCast>(bf, cur, mf);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                reinterpret_cast<__ubuf__ bfloat16_t*>(kMxOutUb) + r * dim + cb, bf, mf);
        }
    }
}

#endif // __DAV_VEC__

// Scalar-read word/byte indices pinned to the ABI layouts (any abi.h layout
// change breaks the build here instead of silently reading wrong fields).
#define MX_ASSERT_FIELD(T, f, off) static_assert(offsetof(T, f) == (off), #T "." #f " offset changed")
MX_ASSERT_FIELD(Mxfp8MetadataHeader, magic, 0);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, abi_version, 4);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, plan_valid, 8);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, format_mode, 12);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, layout, 16);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, num_splits, 40);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, batch, 44);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, num_heads_q, 48);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, head_dim_v, 60);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, total_q_blocks, 96);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, block_dim, 108);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, combine_cores, 116);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, off_q_starts, 152);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, off_q_lengths, 160);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, off_qblock_prefix, 176);
MX_ASSERT_FIELD(Mxfp8MetadataHeader, off_combine, 208);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, row_max_bytes, 0);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, row_sum_bytes, 8);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, partial_o_bytes, 16);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, row_max_s0, 56);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, row_max_s1, 60);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, partial_o_s0, 64);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, partial_o_s1, 68);
MX_ASSERT_FIELD(Mxfp8CombineDescriptor, partial_o_s2, 72);
#undef MX_ASSERT_FIELD

// The plan is an opaque tensor and may have been cloned for graph replay.
__aicore__ inline bool MxPlanMatches(const Mxfp8FwdLaunchArgs& a, const GlobalTensor<uint32_t>& h)
{
    using Header = Mxfp8MetadataHeader;
    if (h.GetValue(offsetof(Header, magic) / 4) != kMagic ||
        h.GetValue(offsetof(Header, abi_version) / 4) != kAbiVersion ||
        h.GetValue(offsetof(Header, plan_valid) / 4) != kPlanValid ||
        h.GetValue(offsetof(Header, format_mode) / 4) != kModeMxfp8Fwd ||
        h.GetValue(offsetof(Header, batch) / 4) != a.batch ||
        h.GetValue(offsetof(Header, num_heads_q) / 4) != a.num_heads_q ||
        h.GetValue(offsetof(Header, num_heads_kv) / 4) != a.num_heads_kv ||
        h.GetValue(offsetof(Header, head_dim) / 4) != a.head_dim ||
        h.GetValue(offsetof(Header, head_dim_v) / 4) != a.head_dim_v ||
        h.GetValue(offsetof(Header, layout) / 4) != a.layout ||
        h.GetValue(offsetof(Header, page_size) / 4) != a.page_size ||
        h.GetValue(offsetof(Header, max_blocks) / 4) > a.max_blocks ||
        h.GetValue(offsetof(Header, block_dim) / 4) != a.block_dim ||
        h.GetValue(offsetof(Header, q_capacity) / 4) != a.q_capacity ||
        h.GetValue(offsetof(Header, split_capacity) / 4) != a.split_capacity)
        return false;
    const uint32_t ns = h.GetValue(offsetof(Header, num_splits) / 4);
    if (ns < 1 || ns > a.split_capacity || (a.num_splits && ns != a.num_splits) || (ns > 1 && !a.workspace))
        return false;
    if (a.page_size) {
        const uint32_t pages = h.GetValue(offsetof(Header, total_pages) / 4);
        if (pages != UINT32_MAX && pages != a.k_blocks)
            return false;
    } else if (a.layout != kLayoutTnd && h.GetValue(offsetof(Header, kv_capacity) / 4) > a.kv_capacity) {
        return false;
    }
    if (a.layout == kLayoutTnd) {
        if (MxBind<int32_t>(a.metadata + Mxfp8OffsetQStarts(a.batch)).GetValue(a.batch) != a.q_total_rows)
            return false;
        if (!a.page_size &&
            (MxBind<uint32_t>(a.metadata + Mxfp8OffsetKvPrefix(a.batch)).GetValue(a.batch) > a.kv_capacity ||
             MxBind<uint32_t>(a.metadata + Mxfp8OffsetVscalePrefix(a.batch)).GetValue(a.batch) > a.vscale_chunks))
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Split merge kernel: pure vector, combines per-(row, head, split) partials.
// Launched with <<<args.block_dim, nullptr, stream>>>; every core consults the
// plan and idles/writes nothing when it says no merge.
// ---------------------------------------------------------------------------
__global__ __aicore__ void FAMxMerge(Mxfp8FwdLaunchArgs args)
{
#ifdef __DAV_VEC__
    // Plan header fields are read as scalars (struct-typed GetValue cannot
    // copy from the __gm__ address space in this CANN); the word indices are
    // pinned to abi.h by static_assert below.
    const auto headGm = MxBind<uint32_t>(args.metadata);
    if (!MxPlanMatches(args, headGm))
        return;
    const uint32_t layout = headGm.GetValue(4);
    const uint32_t numSplits = headGm.GetValue(10);
    const uint32_t batch = headGm.GetValue(11);
    const uint32_t numHeadsQ = headGm.GetValue(12);
    const uint32_t headDimV = headGm.GetValue(15);
    const uint32_t totalQBlocks = headGm.GetValue(24);
    const uint32_t blockDim = headGm.GetValue(27);
    const uint32_t combineCores = headGm.GetValue(29);
    if (combineCores == 0 || numSplits <= 1) {
        return;
    }
    if (numHeadsQ != args.num_heads_q || headDimV != args.head_dim_v || layout != args.layout ||
        blockDim != args.block_dim || batch != args.batch || headDimV > kMergeDimMax || args.workspace == 0) {
        return;
    }
    const uint64_t offQStarts = Mxfp8OffsetQStarts(batch);
    const uint64_t offQLengths = Mxfp8OffsetQLengths(batch);
    const uint64_t offQblockPrefix = Mxfp8OffsetQblockPrefix(batch);
    const uint64_t offCombine = Mxfp8OffsetCombine(batch, args.split_capacity);

    // Combine descriptor fields (byte offsets pinned by static_assert below).
    const auto cmbGm = MxBind<uint32_t>(args.metadata + offCombine);
    const uint32_t rmBytesLo = cmbGm.GetValue(0);
    const uint32_t rmBytesHi = cmbGm.GetValue(1);
    const uint32_t rsBytesLo = cmbGm.GetValue(2);
    const uint32_t rsBytesHi = cmbGm.GetValue(3);
    const uint32_t poBytesLo = cmbGm.GetValue(4);
    const uint32_t poBytesHi = cmbGm.GetValue(5);
    const uint32_t rowMaxS0 = cmbGm.GetValue(14);
    const uint32_t rowMaxS1 = cmbGm.GetValue(15);
    const uint32_t partialS0 = cmbGm.GetValue(16);
    const uint32_t partialS1 = cmbGm.GetValue(17);
    const uint32_t partialS2 = cmbGm.GetValue(18);
    // Defensive stride sanity (reject layouts that cannot be gathered safely).
    if (rowMaxS1 != numSplits || rowMaxS0 < numSplits || partialS2 < headDimV) {
        return;
    }

    const uint32_t dim = headDimV;
    const uint32_t qHeads = numHeadsQ;
    const uint32_t splits = numSplits;
    const uint32_t grid = totalQBlocks * qHeads * 2;
    const uint32_t worker = GetBlockIdx();
    const uint32_t workers = GetBlockNum();
    const bool tnd = layout == kLayoutTnd;

    const auto qStarts = MxBind<int32_t>(args.metadata + offQStarts);
    const auto qLengths = MxBind<int32_t>(args.metadata + offQLengths);
    const auto qblockPrefix = MxBind<uint32_t>(args.metadata + offQblockPrefix);

    const uint64_t rmBytes = static_cast<uint64_t>(rmBytesLo) | (static_cast<uint64_t>(rmBytesHi) << 32);
    const uint64_t rsBytes = static_cast<uint64_t>(rsBytesLo) | (static_cast<uint64_t>(rsBytesHi) << 32);
    const uint64_t poBytes = static_cast<uint64_t>(poBytesLo) | (static_cast<uint64_t>(poBytesHi) << 32);
    if (rsBytes <= rmBytes || poBytes <= rsBytes) {
        return;
    }
    auto rmGm = MxBind<float>(args.workspace + rmBytes);
    DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(rmGm);
    const auto rsGm = MxBind<float>(args.workspace + rsBytes);
    const auto poGm = MxBind<float>(args.workspace + poBytes);
    const auto oGm = MxBind<bfloat16_t>(args.out);
    const auto lseGm = MxBind<float>(args.lse);

    const int64_t oRowStride = static_cast<int64_t>(qHeads) * dim; // BF16 elements, contiguous O
    LocalTensor<float> maxT(TPosition::VECCALC, kMxMsUb, kMxStatTileBytes / sizeof(float));
    LocalTensor<float> sumT(TPosition::VECCALC, kMxLsUb, kMxStatTileBytes / sizeof(float));
    LocalTensor<float> oT(TPosition::VECCALC, kMxOTileUb, kMergeRows * kMergeDimMax);
    LocalTensor<bfloat16_t> outT(TPosition::VECCALC, kMxOutUb, kMergeRows * kMergeDimMax);
    LocalTensor<float> lseT(TPosition::VECCALC, kMxLseUb, kMergeRows);

    for (uint32_t task = worker; task < grid; task += workers) {
        const uint32_t sub = task % 2;
        const uint32_t qblockLin = (task / 2) / qHeads;
        const uint32_t head = (task / 2) % qHeads;
        uint32_t seq = 0;
        while (seq + 1 < batch + 1 && qblockPrefix.GetValue(seq + 1) <= qblockLin) {
            ++seq;
        }
        const uint32_t qblock = qblockLin - qblockPrefix.GetValue(seq);
        const int32_t qlen = qLengths.GetValue(seq);
        const int32_t rows = min(static_cast<int32_t>(128), qlen - static_cast<int32_t>(qblock * 128));
        if (rows <= 0) {
            continue;
        }
        const int32_t myRows = max(0, min(static_cast<int32_t>(64), rows - static_cast<int32_t>(sub) * 64));
        if (myRows <= 0) {
            continue;
        }
        const int64_t qstartPhys = static_cast<int64_t>(qStarts.GetValue(seq)) + qblock * 128;
        const uint64_t statBase = static_cast<uint64_t>(qstartPhys) * rowMaxS0 +
                                  static_cast<uint64_t>(head) * rowMaxS1 + static_cast<uint64_t>(sub) * 64 * rowMaxS0;
        const uint64_t oTileBase =
            static_cast<uint64_t>(qstartPhys + sub * 64) * partialS0 + static_cast<uint64_t>(head) * partialS1;

        // Each DMA block holds up to eight adjacent splits for one query row.
        // Its tail still occupies one 32-byte block in UB.
        const auto statCopy = [=](uint32_t firstSplit) __aicore__ {
            const uint32_t count = min(kMxStatSplits, splits - firstSplit);
            return DataCopyExtParams(myRows, count * sizeof(float),
                                     static_cast<int64_t>(rowMaxS0 - count) * sizeof(float), 0, 0);
        };
        const auto noPad = DataCopyPadExtParams<float>(false, 0, 0, 0.0f);
        MxMergeInitState();

        // Pass 1: global row max + NaN-or over splits.
        for (uint32_t s = 0; s < splits; ++s) {
            const uint32_t splitInBlock = s % kMxStatSplits;
            if (splitInBlock == 0) {
                MxFence<HardEvent::V_MTE2>();
                DataCopyPad(maxT, rmGm[statBase + s], statCopy(s), noPad);
                MxFence<HardEvent::MTE2_V>();
            }
            MxMergeMaxUpdate(static_cast<uint32_t>(myRows), splitInBlock);
        }

        MxMergeResetForPass2(dim);

        // Pass 2: weights, weighted sum and unnormalized numerator.
        for (uint32_t s = 0; s < splits; ++s) {
            const uint32_t splitInBlock = s % kMxStatSplits;
            MxFence<HardEvent::V_MTE2>();
            if (splitInBlock == 0) {
                const auto params = statCopy(s);
                DataCopyPad(maxT, rmGm[statBase + s], params, noPad);
                DataCopyPad(sumT, rsGm[statBase + s], params, noPad);
            }
            DataCopyPad(oT, poGm[oTileBase + static_cast<uint64_t>(s) * partialS2],
                        DataCopyExtParams(static_cast<uint16_t>(myRows), static_cast<uint32_t>(dim) * 4,
                                          static_cast<int64_t>(partialS0 - dim) * 4, 0, 0),
                        noPad);
            MxFence<HardEvent::MTE2_V>();
            MxMergeAccum(static_cast<uint32_t>(myRows), dim, splitInBlock);
        }

        // Finish: normalize, pack bf16, write LSE into UB.
        MxMergeFinish(static_cast<uint32_t>(myRows), dim);

        // Scatter O (BF16) and LSE with contiguous logical strides.
        const int64_t oBase =
            (qstartPhys + static_cast<int64_t>(sub) * 64) * oRowStride + static_cast<int64_t>(head) * dim;
        const int64_t lseBase =
            tnd ? static_cast<int64_t>(head) * args.q_rows + qstartPhys + static_cast<int64_t>(sub) * 64
                : static_cast<int64_t>(seq) * qHeads * args.q_rows + static_cast<int64_t>(head) * args.q_rows +
                      qblock * 128 + static_cast<int64_t>(sub) * 64;
        MxFence<HardEvent::V_MTE3>();
        DataCopyPad(oGm[oBase], outT,
                    DataCopyExtParams(static_cast<uint16_t>(myRows), static_cast<uint32_t>(dim) * 2, 0,
                                      static_cast<int64_t>(oRowStride - dim) * 2, 0));
        if (args.lse != 0) {
            DataCopyPad(lseGm[lseBase], lseT, DataCopyExtParams(1, static_cast<uint32_t>(myRows) * 4, 0, 0, 0));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
#endif
}

} // namespace kernel
} // namespace fa_mxfp8

#endif // FLASH_ATTN_MXFP8_950_CSRC_SPLIT_MERGE_HPP
