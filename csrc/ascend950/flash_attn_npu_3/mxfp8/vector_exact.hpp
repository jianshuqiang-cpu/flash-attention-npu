/**
 * Copyright (c) 2026, Minghua Shen.
 * Portions Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * The softcap, PV epilogue and merge helpers originate from FA4's native port.
 * The probability path implements FIA full-MX DN softmax with quant_scale_p=1.
 * Each 512-key block has two 256-key bases. The first half is compensated
 * in the Cube's E8M0 P operand; the denominator uses the FP32 probabilities.
 */
#ifndef FAI950_MX_VECTOR_EXACT_HPP
#define FAI950_MX_VECTOR_EXACT_HPP

#include <cstdint>
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

// RNE packing traits: CAST_RINT is ties-to-even (the vector Cast with
// CAST_ROUND is not).
constexpr CastTrait mx_rne0 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait mx_rne1 = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait mx_rne2 = {RegLayout::TWO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait mx_rne3 = {RegLayout::THREE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait mx_e8m0 = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

// FIA rounds the final BF16 output to nearest with ties away from zero.
constexpr CastTrait mx_short_out0 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait mx_short_out1 = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// ---------------------------------------------------------------------------
// Softcap, FA3 order: y = softcap * tanh(scale * raw / softcap).
// Computed as y = softcap * (1 - e^{-2v}) / (1 + e^{-2v}) with v = raw*scale/softcap
// and the exponential clipped at 17.6 (matching the FA4-native ApplySoftcap
// and the FA3 logits = softcap * tanh(softmax_scale * qk / softcap) contract).
// Applied in place on the FP32 score tile before the group-max pass.
// ---------------------------------------------------------------------------
__simd_vf__ inline void mx_softcap_vf(__ubuf__ float* src, int32_t rows, float scale, float softcap)
{
    uint32_t active = uint32_t(rows);
    MaskReg af = UpdateMask<float>(active);
    RegTensor<float> v, num, den;
    LoadAlign(v, src);
    Muls(v, v, scale / softcap, af);
    Muls(v, v, -2.0f, af);
    Mins(v, v, 17.6f, af);
    Exp(v, v, af);
    Duplicate(num, softcap);
    Axpy(num, v, -softcap, af);
    Adds(den, v, 1.0f, af);
    Div(v, num, den, af);
    StoreAlign(src, v, af);
}

extern "C" [aicore] __attribute__((always_inline)) void flex_mx_softcap(uint64_t src, int32_t rows, float scale,
                                                                        float softcap) {
    mx_softcap_vf(reinterpret_cast<__ubuf__ float*>(src), rows, scale, softcap);
}

// ---------------------------------------------------------------------------
// One register spans the same key for 64 query rows. Store four consecutive
// E4M3 bytes per row directly in the NZ layout consumed by the Cube.
__simd_callee__ inline void MxPackFourKeys(__ubuf__ float* score, __ubuf__ uint32_t* dst,
                                           RegTensor<float>& basis, RegTensor<float>& even, RegTensor<float>& odd,
                                           RegTensor<uint32_t>& index, MaskReg& all, MaskReg& bytes, float scale)
{
    RegTensor<float> x0, x1, x2, x3;
    LoadAlign(x0, score);
    LoadAlign(x1, score + 64);
    LoadAlign(x2, score + 128);
    LoadAlign(x3, score + 192);
    Muls(x0, x0, scale, all);
    Muls(x1, x1, scale, all);
    Muls(x2, x2, scale, all);
    Muls(x3, x3, scale, all);
    FusedExpSub(x0, x0, basis, all);
    FusedExpSub(x1, x1, basis, all);
    FusedExpSub(x2, x2, basis, all);
    FusedExpSub(x3, x3, basis, all);
    Add(even, even, x0, all);
    Add(odd, odd, x1, all);
    Add(even, even, x2, all);
    Add(odd, odd, x3, all);
    RegTensor<fp8_e4m3fn_t> p0, p1, p2, p3;
    Cast<fp8_e4m3fn_t, float, mx_rne0>(p0, x0, all);
    Cast<fp8_e4m3fn_t, float, mx_rne1>(p1, x1, all);
    Cast<fp8_e4m3fn_t, float, mx_rne2>(p2, x2, all);
    Cast<fp8_e4m3fn_t, float, mx_rne3>(p3, x3, all);
    RegTensor<uint8_t> packed;
    Or(packed, reinterpret_cast<RegTensor<uint8_t>&>(p0), reinterpret_cast<RegTensor<uint8_t>&>(p1), bytes);
    Or(packed, packed, reinterpret_cast<RegTensor<uint8_t>&>(p2), bytes);
    Or(packed, packed, reinterpret_cast<RegTensor<uint8_t>&>(p3), bytes);
    Scatter(dst, reinterpret_cast<RegTensor<uint32_t>&>(packed), index, all);
}

// FIA accumulates the even and odd keys of each 64-key quarter separately.
// The eight accumulators are reduced in the same order for full and tail blocks.
template <bool TWO_TILES>
__simd_vf__ inline void MxPackHalf(__ubuf__ float* score, __ubuf__ float* nextScore, __ubuf__ uint32_t* dst,
                                   __ubuf__ float* safeMax, __ubuf__ float* halfSum, float scale)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<int32_t> lane;
    RegTensor<uint32_t> index;
    Arange(lane, 0);
    ShiftLefts(index, reinterpret_cast<RegTensor<uint32_t>&>(lane), int16_t(3), all);
    RegTensor<float> basis, e0, e1, e2, e3, o0, o1, o2, o3;
    LoadAlign(basis, safeMax);
    Duplicate(e0, 0.0f, all);
    e1 = e0;
    e2 = e0;
    e3 = e0;
    o0 = e0;
    o1 = e0;
    o2 = e0;
    o3 = e0;
    for (uint16_t key = 0; key < 64; key += 4) {
        const uint32_t nz = (key / 32) * 512 + (key % 32) / 4;
        MxPackFourKeys(score + key * 64, dst + nz, basis, e0, o0, index, all, bytes, scale);
        MxPackFourKeys(score + (key + 64) * 64, dst + nz + 1024, basis, e1, o1, index, all, bytes, scale);
        if constexpr (TWO_TILES) {
            MxPackFourKeys(nextScore + key * 64, dst + nz + 2048, basis, e2, o2, index, all, bytes, scale);
            MxPackFourKeys(nextScore + (key + 64) * 64, dst + nz + 3072, basis, e3, o3, index, all, bytes, scale);
        }
    }
    Add(e0, e0, e1, all);
    Add(o0, o0, o1, all);
    if constexpr (TWO_TILES) {
        Add(e2, e2, e3, all);
        Add(o2, o2, o3, all);
        Add(e0, e0, e2, all);
        Add(o0, o0, o2, all);
    }
    Add(e0, e0, o0, all);
    StoreAlign(halfSum, e0, all);
}

// ---------------------------------------------------------------------------
// FP32 online accumulation of PV into acc (native port of _mx_exact_accumulate):
//   first: acc = pv; else acc = acc * alpha + pv, per 64-lane row over the value channels.
// ---------------------------------------------------------------------------
template <bool FIRST>
__simd_callee__ inline void mx_accumulate_four_channels(__ubuf__ float* acc, __ubuf__ float* pv,
                                                        RegTensor<float>& alpha, MaskReg& all)
{
    RegTensor<float> p0, p1, p2, p3;
    LoadAlign(p0, pv);
    LoadAlign(p1, pv + 64);
    LoadAlign(p2, pv + 128);
    LoadAlign(p3, pv + 192);
    if constexpr (!FIRST) {
        RegTensor<float> a0, a1, a2, a3;
        LoadAlign(a0, acc);
        LoadAlign(a1, acc + 64);
        LoadAlign(a2, acc + 128);
        LoadAlign(a3, acc + 192);
        Mul(a0, a0, alpha, all);
        Mul(a1, a1, alpha, all);
        Mul(a2, a2, alpha, all);
        Mul(a3, a3, alpha, all);
        Add(p0, a0, p0, all);
        Add(p1, a1, p1, all);
        Add(p2, a2, p2, all);
        Add(p3, a3, p3, all);
    }
    StoreAlign(acc, p0, all);
    StoreAlign(acc + 64, p1, all);
    StoreAlign(acc + 128, p2, all);
    StoreAlign(acc + 192, p3, all);
}

__simd_vf__ inline void mx_exact_accumulate_vf(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* alpha,
                                               uint32_t dim, bool first)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factor;
    // Both supported value dimensions (128 and 192) are divisible by four.
    if (first) {
        for (uint32_t d = 0; d < dim; d += 4) {
            mx_accumulate_four_channels<true>(acc + d * 64, pv + d * 64, factor, all);
        }
    } else {
        LoadAlign(factor, alpha);
        for (uint32_t d = 0; d < dim; d += 4) {
            mx_accumulate_four_channels<false>(acc + d * 64, pv + d * 64, factor, all);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void flex_mx_exact_accumulate(uint64_t acc, uint64_t pv,
                                                                                 uint64_t alpha, uint32_t dim,
                                                                                 int32_t first) {
    mx_exact_accumulate_vf((__ubuf__ float*)acc, (__ubuf__ float*)pv, (__ubuf__ float*)alpha, dim, first != 0);
}

// ---------------------------------------------------------------------------
// Normalize the last PV, cast to BF16 and transpose to the padded output rows.
template <bool FIRST, int32_t DIM = 128>
__simd_vf__ inline void mx_exact_finish_vf(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* alphap,
                                           __ubuf__ float* mp, __ubuf__ float* lp, __ubuf__ float* bp,
                                           __ubuf__ bfloat16_t* out, __ubuf__ float* lse)
{
    using OUT = bfloat16_t;
    constexpr int32_t dim = DIM;
    MaskReg af = CreateMask<float, MaskPattern::ALL>();
    MaskReg ah = CreateMask<uint16_t, MaskPattern::ALL>();
    // Round the quotient once before BF16 conversion, as in FIA FlashUpdateLastNew.
    // Empty rows substitute one and invalid rows propagate NaN.
    constexpr static LnSpecificMode logarithm = {MaskMergeMode::ZEROING, LnAlgo::PRECISION_1ULP_FTZ_TRUE};
    MaskReg nonempty, invalid, active;
    RegTensor<float> den, one, zero, nan, m, l, bad, alpha, previous;
    LoadAlign(den, lp);
    LoadAlign(m, mp);
    LoadAlign(bad, bp);
    LoadAlign(alpha, alphap);
    Duplicate(one, 1.f);
    Duplicate(zero, 0.f);
    Duplicate(nan, __builtin_nanf(""));
    Compares<float, CMPMODE::GT>(nonempty, den, 0.f, af);
    Compares<float, CMPMODE::GT>(invalid, bad, 0.f, af);
    Select(den, den, one, nonempty);
    Select(den, nan, den, invalid);
    Or(active, nonempty, invalid, af);
    Ln<float, &logarithm>(l, den, af);
    Add(l, l, m, af);
    Select(l, nan, l, invalid);
    StoreAlign(lse, l, af);
    for (uint16_t d = 0; d < dim; d += 16) {
        RegTensor<float> r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
        RegTensor<OUT> low, high;
        LoadAlign(r0, pv + (d + 0) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 0) * 64);
            Mul(previous, previous, alpha, af);
            Add(r0, previous, r0, af);
        }
        LoadAlign(r1, pv + (d + 1) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 1) * 64);
            Mul(previous, previous, alpha, af);
            Add(r1, previous, r1, af);
        }
        LoadAlign(r2, pv + (d + 2) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 2) * 64);
            Mul(previous, previous, alpha, af);
            Add(r2, previous, r2, af);
        }
        LoadAlign(r3, pv + (d + 3) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 3) * 64);
            Mul(previous, previous, alpha, af);
            Add(r3, previous, r3, af);
        }
        LoadAlign(r4, pv + (d + 4) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 4) * 64);
            Mul(previous, previous, alpha, af);
            Add(r4, previous, r4, af);
        }
        LoadAlign(r5, pv + (d + 5) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 5) * 64);
            Mul(previous, previous, alpha, af);
            Add(r5, previous, r5, af);
        }
        LoadAlign(r6, pv + (d + 6) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 6) * 64);
            Mul(previous, previous, alpha, af);
            Add(r6, previous, r6, af);
        }
        LoadAlign(r7, pv + (d + 7) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 7) * 64);
            Mul(previous, previous, alpha, af);
            Add(r7, previous, r7, af);
        }
        LoadAlign(r8, pv + (d + 8) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 8) * 64);
            Mul(previous, previous, alpha, af);
            Add(r8, previous, r8, af);
        }
        LoadAlign(r9, pv + (d + 9) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 9) * 64);
            Mul(previous, previous, alpha, af);
            Add(r9, previous, r9, af);
        }
        LoadAlign(r10, pv + (d + 10) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 10) * 64);
            Mul(previous, previous, alpha, af);
            Add(r10, previous, r10, af);
        }
        LoadAlign(r11, pv + (d + 11) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 11) * 64);
            Mul(previous, previous, alpha, af);
            Add(r11, previous, r11, af);
        }
        LoadAlign(r12, pv + (d + 12) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 12) * 64);
            Mul(previous, previous, alpha, af);
            Add(r12, previous, r12, af);
        }
        LoadAlign(r13, pv + (d + 13) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 13) * 64);
            Mul(previous, previous, alpha, af);
            Add(r13, previous, r13, af);
        }
        LoadAlign(r14, pv + (d + 14) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 14) * 64);
            Mul(previous, previous, alpha, af);
            Add(r14, previous, r14, af);
        }
        LoadAlign(r15, pv + (d + 15) * 64);
        if constexpr (!FIRST) {
            LoadAlign(previous, acc + (d + 15) * 64);
            Mul(previous, previous, alpha, af);
            Add(r15, previous, r15, af);
        }
        Div(r0, r0, den, af);
        Select(r0, r0, zero, active);
        Div(r1, r1, den, af);
        Select(r1, r1, zero, active);
        Div(r2, r2, den, af);
        Select(r2, r2, zero, active);
        Div(r3, r3, den, af);
        Select(r3, r3, zero, active);
        Div(r4, r4, den, af);
        Select(r4, r4, zero, active);
        Div(r5, r5, den, af);
        Select(r5, r5, zero, active);
        Div(r6, r6, den, af);
        Select(r6, r6, zero, active);
        Div(r7, r7, den, af);
        Select(r7, r7, zero, active);
        Div(r8, r8, den, af);
        Select(r8, r8, zero, active);
        Div(r9, r9, den, af);
        Select(r9, r9, zero, active);
        Div(r10, r10, den, af);
        Select(r10, r10, zero, active);
        Div(r11, r11, den, af);
        Select(r11, r11, zero, active);
        Div(r12, r12, den, af);
        Select(r12, r12, zero, active);
        Div(r13, r13, den, af);
        Select(r13, r13, zero, active);
        Div(r14, r14, den, af);
        Select(r14, r14, zero, active);
        Div(r15, r15, den, af);
        Select(r15, r15, zero, active);
        Cast<OUT, float, mx_short_out0>(low, r0, af);
        Cast<OUT, float, mx_short_out1>(high, r1, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r0), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r2, af);
        Cast<OUT, float, mx_short_out1>(high, r3, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r1), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r4, af);
        Cast<OUT, float, mx_short_out1>(high, r5, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r2), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r6, af);
        Cast<OUT, float, mx_short_out1>(high, r7, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r3), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r8, af);
        Cast<OUT, float, mx_short_out1>(high, r9, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r4), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r10, af);
        Cast<OUT, float, mx_short_out1>(high, r11, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r5), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r12, af);
        Cast<OUT, float, mx_short_out1>(high, r13, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r6), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Cast<OUT, float, mx_short_out0>(low, r14, af);
        Cast<OUT, float, mx_short_out1>(high, r15, af);
        Or(reinterpret_cast<RegTensor<uint16_t>&>(r7), reinterpret_cast<RegTensor<uint16_t>&>(low),
           reinterpret_cast<RegTensor<uint16_t>&>(high), ah);
        Interleave(r0, r4, r0, r4);
        Interleave(r1, r5, r1, r5);
        Interleave(r2, r6, r2, r6);
        Interleave(r3, r7, r3, r7);
        Interleave(r0, r2, r0, r2);
        Interleave(r1, r3, r1, r3);
        Interleave(r4, r6, r4, r6);
        Interleave(r5, r7, r5, r7);
        Interleave(r0, r1, r0, r1);
        Interleave(r2, r3, r2, r3);
        Interleave(r4, r5, r4, r5);
        Interleave(r6, r7, r6, r7);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 0 * 8 * (dim + 16) / 2, r0, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 1 * 8 * (dim + 16) / 2, r1, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 2 * 8 * (dim + 16) / 2, r2, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 3 * 8 * (dim + 16) / 2, r3, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 4 * 8 * (dim + 16) / 2, r4, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 5 * 8 * (dim + 16) / 2, r5, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 6 * 8 * (dim + 16) / 2, r6, (dim + 16) / 16, af);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(
            reinterpret_cast<__ubuf__ float*>(out) + d / 2 + 7 * 8 * (dim + 16) / 2, r7, (dim + 16) / 16, af);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void flex_mx_exact_finish(uint64_t a, uint64_t pv, uint64_t alpha,
                                                                             uint64_t m, uint64_t l, uint64_t b,
                                                                             uint64_t y, uint64_t e, int32_t first) {
    if (first)
        mx_exact_finish_vf<true, 128>((__ubuf__ float*)a, (__ubuf__ float*)pv, (__ubuf__ float*)alpha,
                                      (__ubuf__ float*)m, (__ubuf__ float*)l, (__ubuf__ float*)b,
                                      (__ubuf__ bfloat16_t*)y, (__ubuf__ float*)e);
    else
        mx_exact_finish_vf<false, 128>((__ubuf__ float*)a, (__ubuf__ float*)pv, (__ubuf__ float*)alpha,
                                       (__ubuf__ float*)m, (__ubuf__ float*)l, (__ubuf__ float*)b,
                                       (__ubuf__ bfloat16_t*)y, (__ubuf__ float*)e);
}

// D192 variant: dim in {128, 192} (16-multiple); same scratch interleave,
// output pitch (dim+16)/2 halfs per row.
extern "C" [aicore]
    __attribute__((always_inline)) void flex_mx_exact_finish_d(uint64_t a, uint64_t pv, uint64_t alpha, uint64_t m,
                                                               uint64_t l, uint64_t b, uint64_t y, uint64_t e,
                                                               int32_t dim, int32_t first) {
        if (dim == 192) {
            if (first)
                mx_exact_finish_vf<true, 192>((__ubuf__ float*)a, (__ubuf__ float*)pv, (__ubuf__ float*)alpha,
                                              (__ubuf__ float*)m, (__ubuf__ float*)l, (__ubuf__ float*)b,
                                              (__ubuf__ bfloat16_t*)y, (__ubuf__ float*)e);
            else
                mx_exact_finish_vf<false, 192>((__ubuf__ float*)a, (__ubuf__ float*)pv, (__ubuf__ float*)alpha,
                                               (__ubuf__ float*)m, (__ubuf__ float*)l, (__ubuf__ float*)b,
                                               (__ubuf__ bfloat16_t*)y, (__ubuf__ float*)e);
        } else {
            flex_mx_exact_finish(a, pv, alpha, m, l, b, y, e, first);
        }
    }

#endif // FAI950_MX_VECTOR_EXACT_HPP
