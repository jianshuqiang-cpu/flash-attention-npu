// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "kernel_operator.h"
#include "fwd_storage.h"

struct FwdBatchOffsets {
    uint64_t q;
    uint64_t qv;
    uint64_t k;
    uint64_t v;
    uint64_t outputToken;
    uint64_t lse;
    uint64_t blockTable;
};

// Compute batch offsets from already-fetched packed prefix tokens (zero GM reads).
template <bool Packed, bool Paged>
__aicore__ __attribute__((always_inline)) inline FwdBatchOffsets
GetFwdBatchOffsetsFromPrefix(const FwdStorageParams& storage, uint32_t batch, uint32_t maxQ, uint32_t heads,
                             uint32_t blockTableStride, uint64_t prevQToken, uint64_t prevKvToken)
{
    FwdBatchOffsets offsets{};
    if constexpr (Packed) {
        offsets.outputToken = prevQToken;
        offsets.q = prevQToken * static_cast<uint64_t>(storage.q.token);
        offsets.qv = prevQToken * static_cast<uint64_t>(storage.qv.token);
        offsets.lse = prevQToken;
    } else {
        offsets.outputToken = static_cast<uint64_t>(batch) * maxQ;
        offsets.q = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.q.outer);
        offsets.qv = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.qv.outer);
        offsets.lse = offsets.outputToken * heads;
    }
    if constexpr (Paged) {
        offsets.blockTable = static_cast<uint64_t>(batch) * blockTableStride;
    } else if constexpr (Packed) {
        if (storage.packedKV != 0U) {
            offsets.k = prevKvToken * static_cast<uint64_t>(storage.k.token);
            offsets.v = prevKvToken * static_cast<uint64_t>(storage.v.token);
        } else {
            offsets.k = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.k.outer);
            offsets.v = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.v.outer);
        }
    } else {
        offsets.k = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.k.outer);
        offsets.v = static_cast<uint64_t>(batch) * static_cast<uint64_t>(storage.v.outer);
    }
    return offsets;
}

// Dense operands have independent batch strides. Packed operands index tokens
// by their cumulative sequence offsets. Paged K/V resolve the page in the tile copy.
template <bool Packed, bool Paged>
__aicore__ __attribute__((always_inline)) inline FwdBatchOffsets
GetFwdBatchOffsets(const FwdStorageParams& storage, uint32_t batch, uint32_t maxQ, uint32_t heads,
                   uint32_t blockTableStride, AscendC::GlobalTensor<int32_t>& cuQ, AscendC::GlobalTensor<int32_t>& cuK)
{
    uint64_t prevQToken = 0;
    uint64_t prevKvToken = 0;
    if constexpr (Packed) {
        prevQToken = static_cast<uint64_t>(cuQ.GetValue(batch));
        if constexpr (!Paged) {
            if (storage.packedKV != 0U) {
                prevKvToken = static_cast<uint64_t>(cuK.GetValue(batch));
            }
        }
    }
    return GetFwdBatchOffsetsFromPrefix<Packed, Paged>(storage, batch, maxQ, heads, blockTableStride, prevQToken,
                                                       prevKvToken);
}
