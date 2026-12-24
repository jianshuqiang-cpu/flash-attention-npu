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
    const int64_t elemBytes = std::max<int64_t>(1, tensor.element_size());
    const int64_t maxStride = static_cast<int64_t>(UINT32_MAX) / elemBytes;
    auto fits = [&](int axis) {
        return tensor.size(axis) <= 1 ||
               (tensor.stride(axis) >= tensor.size(-1) && tensor.stride(axis) <= maxStride);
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
    const int64_t pageSize = cache.size(1);
    const int64_t heads = cache.size(2);
    const int64_t dim = cache.size(3);
    const bool innerPacked =
        (heads <= 1 || cache.stride(2) == dim) && (pageSize <= 1 || cache.stride(1) == heads * dim);
    if (!innerPacked) {
        return false;
    }
    if (!paged) {
        return cache.is_contiguous();
    }
    return cache.size(0) <= 1 || cache.stride(0) >= pageSize * heads * dim;
}

inline FwdLayout PrepareFwdViews(int64_t layout, bool packedQ, bool packedK, bool paged, bool appendKV, at::Tensor& q,
                                 at::Tensor& k, at::Tensor& v, at::Tensor* qv = nullptr)
{
    TORCH_CHECK(layout >= 0 && layout <= static_cast<int64_t>(FwdLayout::BNSD), "unsupported layout code");
    TORCH_CHECK(layout != static_cast<int64_t>(FwdLayout::TND) || packedQ, "layout code conflicts with cu_seqlens_q");
    TORCH_CHECK(layout != static_cast<int64_t>(FwdLayout::BNSD) || !packedQ, "layout code conflicts with cu_seqlens_q");
    const int64_t expectedQDim = packedQ ? 3 : 4;
    TORCH_CHECK(q.dim() == expectedQDim, "q must be ", expectedQDim, "-dimensional; got ", q.dim(), " dimensions");
    TORCH_CHECK((k.dim() == 3 || k.dim() == 4) && v.dim() == k.dim(),
                "k and v must both be 3-D or 4-D with matching rank");
    if (qv != nullptr && qv->defined()) {
        TORCH_CHECK(qv->dim() == expectedQDim, "qv must be ", expectedQDim, "-dimensional; got ", qv->dim(),
                    " dimensions");
    }
    if (layout == static_cast<int64_t>(FwdLayout::BNSD)) {
        TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 &&
                        (qv == nullptr || !qv->defined() || qv->dim() == 4),
                    "legacy BNSD layout requires 4-dimensional q/k/v/qv");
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
