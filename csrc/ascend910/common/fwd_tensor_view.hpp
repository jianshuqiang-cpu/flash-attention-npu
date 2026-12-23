// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include "fwd_storage.h"

// The 910 tile copies require a contiguous D row, non-negative outer stride,
// and 32-bit non-overlapping token/head strides. Materialize a view only when
// its rows cannot be represented by these copies.
inline at::Tensor PrepareFwdTensor(const at::Tensor& tensor)
{
    auto fits = [&](int axis) {
        return tensor.size(axis) <= 1 ||
               (tensor.stride(axis) >= tensor.size(-1) && tensor.stride(axis) <= UINT32_MAX);
    };
    const bool outerOk = tensor.dim() != 4 || tensor.size(0) <= 1 || tensor.stride(0) >= 0;
    return tensor.stride(-1) == 1 && outerOk && fits(-3) && fits(-2) ? tensor : tensor.contiguous();
}

inline FwdTensorStrides GetFwdStrides(const at::Tensor& tensor)
{
    if (!tensor.defined()) {
        return {0, 0, 0};
    }
    auto stride = [&](int axis) { return tensor.size(axis) == 1 ? tensor.size(-1) : tensor.stride(axis); };
    const int64_t token = stride(-3);
    const int64_t head = stride(-2);
    TORCH_CHECK(tensor.numel() == 0 || (token >= 0 && head >= 0 && token <= UINT32_MAX && head <= UINT32_MAX),
                "token and head strides must fit the 32-bit tile copy");
    return {tensor.dim() == 4 ? tensor.stride(0) : 0, token, head};
}

// Append-KV updates K/V caches in place, so unsupported cache views must be
// rejected rather than silently copied into a temporary buffer.
inline bool IsAppendKvCacheCompatible(const at::Tensor& cache, bool paged)
{
    if (cache.dim() != 4 || cache.stride(3) != 1) {
        return false;
    }
    const int64_t heads = cache.size(2);
    const int64_t dim = cache.size(3);
    const bool innerPacked =
        (cache.size(2) <= 1 || cache.stride(2) == dim) && (cache.size(1) <= 1 || cache.stride(1) == heads * dim);
    if (!innerPacked) {
        return false;
    }
    if (!paged) {
        return cache.is_contiguous();
    }
    return cache.size(0) <= 1 || cache.stride(0) >= 0;
}

inline FwdLayout PrepareFwdViews(int64_t layout, bool packedQ, bool packedK, bool paged, bool appendKV, at::Tensor& q,
                                 at::Tensor& k, at::Tensor& v, at::Tensor* qv = nullptr)
{
    TORCH_CHECK(layout >= 0 && layout <= static_cast<int64_t>(FwdLayout::BNSD), "unsupported layout code");
    TORCH_CHECK(layout != static_cast<int64_t>(FwdLayout::TND) || packedQ, "layout code conflicts with cu_seqlens_q");
    TORCH_CHECK(layout != static_cast<int64_t>(FwdLayout::BNSD) || !packedQ, "layout code conflicts with cu_seqlens_q");
    if (layout == static_cast<int64_t>(FwdLayout::BNSD)) {
        TORCH_CHECK(!paged && !packedK && !appendKV,
                    "legacy BNSD layout requires dense non-paged caches without append-KV");
        q = q.transpose(1, 2);
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);
        if (qv != nullptr && qv->defined()) {
            *qv = qv->transpose(1, 2);
        }
    }
    q = PrepareFwdTensor(q);
    if (qv != nullptr && qv->defined()) {
        *qv = PrepareFwdTensor(*qv);
    }
    if (appendKV) {
        TORCH_CHECK(IsAppendKvCacheCompatible(k, paged) && IsAppendKvCacheCompatible(v, paged),
                    "append-KV requires contiguous dense K/V caches or packed BBND paged K/V caches");
    } else {
        k = PrepareFwdTensor(k);
        v = PrepareFwdTensor(v);
    }
    return packedQ ? FwdLayout::TND : FwdLayout::BSND;
}
