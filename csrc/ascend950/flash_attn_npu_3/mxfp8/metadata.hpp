// Copyright (c) 2026, Minghua Shen.
//
// AICPU scheduler for MXFP8. Scan validates live lengths before WritePlan
// publishes a new plan. An invalid refresh preserves the previous plan.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "aicpu_api.h"
#include "abi.h"
#include "fusion_schedule.hpp"

namespace {

using namespace fa_mxfp8;

// The AICPU entry ALWAYS returns 0: the CANN runtime surfaces any nonzero
// return value of a __global__ __aicpu__ function as an AICPU exception
// (ACL_ERROR_RT_AICPU_EXCEPTION 507018). Rejected creates signal an invalid
// plan through the header. Rejected refreshes leave the last valid plan intact.

inline uint32_t MxCeilDiv(uint32_t a, uint32_t b)
{
    return (b == 0) ? 0 : (a + b - 1) / b;
}

// Per-sequence live KV tiles at 128-row granularity.
inline uint32_t KvTiles(uint32_t kvLen)
{
    return kvLen == 0 ? 0 : MxCeilDiv(kvLen, kKvBlockRows);
}

// Checked 64-bit multiply (false on wraparound).
inline bool MulOver64(uint64_t a, uint64_t b, uint64_t& out)
{
    out = a * b;
    return a != 0 && out / a != b;
}

// Strided read of one int32 length-tensor element at a 64-bit byte offset.
// Fails (ok=false) on a null base, a non-positive stride, or any offset
// arithmetic wraparound. Callers use it only for tensors that must be present.
inline const int32_t* StridedI32(uint64_t base, uint32_t idx, int64_t stride, bool& ok)
{
    if (base == 0 || stride < 1) {
        ok = false;
        return nullptr;
    }
    uint64_t elements = 0;
    uint64_t bytes = 0;
    if (MulOver64(static_cast<uint64_t>(idx), static_cast<uint64_t>(stride), elements) ||
        MulOver64(elements, sizeof(int32_t), bytes) || bytes > UINT64_MAX - base) {
        ok = false;
        return nullptr;
    }
    return reinterpret_cast<const int32_t*>(base + bytes);
}

// Separate physical packed spans from live lengths. V-scale pairs start at
// a fresh 64-token boundary for every physical KV sequence.
struct MxSequence {
    uint32_t qStart, qEnd, qLength, kvSpan, kvLength;
};

bool ReadMxSequence(const Mxfp8MetadataArgs& a, uint32_t b, MxSequence& seq)
{
    bool ok = true;
    auto read = [&ok](uint64_t base, uint32_t index, int64_t stride) -> int64_t {
        const int32_t* p = StridedI32(base, index, stride, ok);
        return p == nullptr ? -1 : *p;
    };
    int64_t qStart = static_cast<int64_t>(b) * a.q_rows;
    int64_t qEnd = qStart + a.q_rows;
    if (a.packed) {
        qStart = read(a.cu_seqlens_q, b, a.cu_seqlens_q_stride);
        qEnd = read(a.cu_seqlens_q, b + 1, a.cu_seqlens_q_stride);
    }
    const int64_t qSpan = qEnd - qStart;
    const int64_t qLen = a.seqused_q ? read(a.seqused_q, b, a.seqused_q_stride) : qSpan;
    int64_t kvLen = a.cache_seqlens ? read(a.cache_seqlens, b, a.cache_seqlens_stride) : 0;
    int64_t kvSpan = kvLen;
    if (a.cu_seqlens_k) {
        const int64_t start = read(a.cu_seqlens_k, b, a.cu_seqlens_k_stride);
        const int64_t end = read(a.cu_seqlens_k, b + 1, a.cu_seqlens_k_stride);
        if (start < 0 || (b == 0 && start != 0) || end < start)
            return false;
        kvSpan = end - start;
        if (!a.cache_seqlens)
            kvLen = kvSpan;
    }
    if (!ok || qStart < 0 || (b == 0 && qStart != 0) || qEnd < qStart || qEnd > a.q_total_rows || qLen < 0 ||
        qLen > qSpan || qSpan > a.q_capacity || kvLen < 0 || kvLen > kvSpan || kvSpan > a.kv_capacity)
        return false;
    seq = {static_cast<uint32_t>(qStart), static_cast<uint32_t>(qEnd), static_cast<uint32_t>(qLen),
           static_cast<uint32_t>(kvSpan), static_cast<uint32_t>(kvLen)};
    return true;
}

// ---------------------------------------------------------------------------
// Phase 0: pure read-only scan. Validates everything and computes the live
// aggregates the plan needs. Writes NOTHING (not even the marker words), so a
// rejected update leaves the previous buffer byte-for-byte intact.
// ---------------------------------------------------------------------------
struct ScanResult {
    bool ok = true;
    bool hasQPadding = false;
    uint32_t maxLiveQ = 0;
    uint64_t totalQBlocks = 0; // live Q-block count across the batch
    uint64_t totalKvTiles = 0; // live KV tile count across the batch
    uint32_t maxWindowTiles = 0; // the visible pages of the largest short query
    uint64_t vscaleChunks = 0; // cumulative 64-token V-scale chunks
    uint64_t kvSum = 0;        // cumulative physical KV tokens
    uint64_t qLiveTotal = 0;   // physical Q span across the batch
    uint32_t effSplits = 1;    // effective split count
};

ScanResult Scan(const Mxfp8MetadataArgs* a)
{
    ScanResult r;
    const uint32_t batch = a->batch;
    const bool packed = a->packed != 0;
    const uint32_t requested = a->num_splits;

    // ---- geometry and static capacity bounds (independent of host checks) ----
    if (batch < 1) {
        r.ok = false;
    }
    if (a->num_heads_q < 1 || a->num_heads_kv < 1 || a->num_heads_q % a->num_heads_kv != 0) {
        r.ok = false;
    }
    if (a->head_dim != 128 && a->head_dim != 192) {
        r.ok = false;
    }
    if (a->head_dim_v != 128 && a->head_dim_v != 192) {
        r.ok = false;
    }
    if (a->page_size != 0 && a->page_size != 128) {
        r.ok = false;
    }
    if (a->page_size != 0 && (a->max_blocks < 1 || a->total_pages < 1)) {
        r.ok = false;
    }
    if (a->block_dim < 1 || a->block_dim > 65536) {
        r.ok = false;
    }
    if (a->layout != kLayoutTnd && a->layout != kLayoutBsnd) {
        r.ok = false;
    }
    if ((a->layout == kLayoutTnd) != packed) {
        r.ok = false;
    }
    if (requested > a->block_dim) {
        r.ok = false;
    }
    if (a->workspace_splits < 1 || a->workspace_splits > a->block_dim) {
        r.ok = false;
    }
    // Forced splits are never silently downgraded: the workspace must be
    // sized for them.
    if (requested >= 2 && requested > a->workspace_splits) {
        r.ok = false;
    }
    if (a->q_total_rows > INT32_MAX) {
        r.ok = false;
    }
    if (!packed && a->q_rows > a->q_capacity) {
        r.ok = false;
    }
    if ((a->cache_seqlens == 0 && a->cu_seqlens_k == 0) || a->meta_out == 0) {
        r.ok = false;
    }
    if (a->cache_seqlens != 0 && a->cache_seqlens_stride < 1) {
        r.ok = false;
    }
    if (packed && (a->cu_seqlens_q == 0 || a->cu_seqlens_q_stride < 1)) {
        r.ok = false;
    }
    if (a->meta_capacity < 12) { // at least the two marker words
        r.ok = false;
    }

    // ---- products that bound stored uint32 arrays (64-bit, checked) ----
    uint64_t prod = 0;
    if (MulOver64(static_cast<uint64_t>(batch), a->q_capacity, prod) || prod > UINT32_MAX) {
        r.ok = false;
    }
    if (Mxfp8MetadataBytes(batch, a->workspace_splits) > a->meta_capacity) {
        r.ok = false;
    }

    for (uint32_t b = 0; b < batch && r.ok; ++b) {
        MxSequence seq{};
        if (!ReadMxSequence(*a, b, seq)) {
            r.ok = false;
            return r;
        }
        r.hasQPadding |= seq.qLength < seq.qEnd - seq.qStart;
        r.qLiveTotal = seq.qEnd; // split scratch uses physical row indices, including padding
        r.totalQBlocks += MxCeilDiv(seq.qLength, kQBlockRows);
        r.vscaleChunks += MxCeilDiv(seq.kvSpan, kVGroupTokens);
        r.kvSum += seq.kvSpan;
        r.totalKvTiles += KvTiles(seq.kvLength);
        if (a->is_local && seq.qLength <= kDecodeMaxQ && a->workspace_splits > 1 && requested == 0) {
            const auto visible = MxVisibleKeys(0, seq.qLength, seq.qLength, seq.kvLength,
                                              a->window_left, a->window_right);
            if (visible.begin < visible.end) {
                r.maxWindowTiles = std::max(r.maxWindowTiles, KvTiles(visible.end) - visible.begin / kKvBlockRows);
            }
        }
        r.maxLiveQ = std::max(r.maxLiveQ, seq.qLength);
    }
    if (!r.ok)
        return r;
    // Every cumulative value below is stored as uint32 in the plan.
    if (r.totalQBlocks > UINT32_MAX || r.vscaleChunks > UINT32_MAX || r.kvSum > UINT32_MAX) {
        r.ok = false;
        return r;
    }

    // ---- effective splits ----
    uint32_t eff = 1;
    const uint64_t splitTiles = a->is_local ? r.maxWindowTiles : r.totalKvTiles;
    if (requested >= 2) {
        eff = requested; // forced: preserved verbatim, never clamped by tiles
    } else if (requested == 0 && a->workspace_splits >= 2 && r.maxLiveQ > 0 && r.maxLiveQ <= kDecodeMaxQ &&
               splitTiles >= kMinAutoSplitTiles) {
        eff = a->workspace_splits;
    } else {
        eff = 1;
    }
    if (eff > a->workspace_splits) {
        r.ok = false; // host sized the workspace for fewer splits
        return r;
    }
    r.effSplits = eff;

    // ---- task grid + stored uint32 bounds (64-bit) ----
    uint64_t grid = 0;
    uint64_t tasks = 0;
    if (MulOver64(r.totalQBlocks, a->num_heads_q, grid) || grid > UINT32_MAX) {
        r.ok = false;
        return r;
    }
    if (MulOver64(grid, eff, tasks) || tasks > UINT32_MAX) {
        r.ok = false;
        return r;
    }
    // Combine descriptor strides must fit uint32: Hq * effSplits * Dv.
    uint64_t strideProd = 0;
    if (MulOver64(static_cast<uint64_t>(a->num_heads_q), eff, strideProd) ||
        MulOver64(strideProd, a->head_dim_v, strideProd) || strideProd > UINT32_MAX) {
        r.ok = false;
        return r;
    }

    // ---- static workspace bound (per-section aligned) vs the allocation ----
    uint64_t cells = 0;
    uint64_t cellBytes = 0;
    uint64_t poBytes = 0;
    if (MulOver64(static_cast<uint64_t>(a->q_total_rows), a->num_heads_q, cells) ||
        MulOver64(cells, a->workspace_splits, cells) || MulOver64(cells, sizeof(float), cellBytes) ||
        MulOver64(cells, static_cast<uint64_t>(a->head_dim_v), poBytes) || MulOver64(poBytes, sizeof(float), poBytes)) {
        r.ok = false;
        return r;
    }
    const uint64_t staticWs = 2 * AlignUp64(cellBytes, kAlign) + AlignUp64(poBytes, kAlign);
    if (a->workspace_splits > 1 && staticWs > a->workspace_capacity) {
        r.ok = false;
        return r;
    }

    return r;
}

// ---------------------------------------------------------------------------
// Phase 1: write the plan. Only called after Scan() passed. The buffer was
// memset to zero first, so magic and plan_valid are 0 until the very end — a
// mid-write abort (only possible under out-of-contract concurrent writers to
// the length tensors, re-validated inline below) leaves the plan marked
// invalid instead of half-valid.
// ---------------------------------------------------------------------------
bool WritePlan(const Mxfp8MetadataArgs* a, const ScanResult& r)
{
    const uint32_t batch = a->batch;
    const bool packed = a->packed != 0;
    const uint64_t planBytes = Mxfp8MetadataBytes(batch, a->workspace_splits);
    const bool withRanges = a->meta_capacity == planBytes + Mxfp8FiaPlanExtra(a->block_dim);

    Mxfp8MetadataHeader* header = reinterpret_cast<Mxfp8MetadataHeader*>(a->meta_out);
    std::memset(header, 0, withRanges ? a->meta_capacity : planBytes); // validity is published last

    int32_t* qStarts = reinterpret_cast<int32_t*>(a->meta_out + Mxfp8OffsetQStarts(batch));
    int32_t* qLengths = reinterpret_cast<int32_t*>(a->meta_out + Mxfp8OffsetQLengths(batch));
    int32_t* kvLengths = reinterpret_cast<int32_t*>(a->meta_out + Mxfp8OffsetKvLengths(batch));
    uint32_t* qblockPrefix = reinterpret_cast<uint32_t*>(a->meta_out + Mxfp8OffsetQblockPrefix(batch));
    uint32_t* vscalePrefix = reinterpret_cast<uint32_t*>(a->meta_out + Mxfp8OffsetVscalePrefix(batch));
    uint32_t* kvPrefix = reinterpret_cast<uint32_t*>(a->meta_out + Mxfp8OffsetKvPrefix(batch));
    Mxfp8SplitDescriptor* splits = reinterpret_cast<Mxfp8SplitDescriptor*>(a->meta_out + Mxfp8OffsetSplits(batch));
    Mxfp8CombineDescriptor* combine =
        reinterpret_cast<Mxfp8CombineDescriptor*>(a->meta_out + Mxfp8OffsetCombine(batch, a->workspace_splits));

    // ---- per-sequence arrays (re-read + inline re-validation) ----
    for (uint32_t b = 0; b < batch; ++b) {
        MxSequence seq{};
        if (!ReadMxSequence(*a, b, seq))
            return false;
        qStarts[b] = seq.qStart;
        qStarts[b + 1] = seq.qEnd;
        qLengths[b] = seq.qLength;
        kvLengths[b] = seq.kvLength;
        qblockPrefix[b + 1] = qblockPrefix[b] + MxCeilDiv(seq.qLength, kQBlockRows);
        vscalePrefix[b + 1] = vscalePrefix[b] + MxCeilDiv(seq.kvSpan, kVGroupTokens);
        kvPrefix[b + 1] = kvPrefix[b] + seq.kvSpan;
    }

    // ---- task grid (single-split tasks count heads) ----
    const uint64_t grid = r.totalQBlocks * a->num_heads_q; // <= UINT32_MAX (Scan)
    uint32_t totalTasks = 0;
    uint32_t activeCores = 0;
    uint32_t combineCores = 0;
    if (r.effSplits > 1) {
        totalTasks = static_cast<uint32_t>(grid * r.effSplits); // <= UINT32_MAX (Scan)
        activeCores = std::min(a->block_dim, std::max(1U, totalTasks));
        combineCores = static_cast<uint32_t>(std::min<uint64_t>(a->block_dim, grid));
    } else {
        totalTasks = static_cast<uint32_t>(grid);
        activeCores = std::min(a->block_dim, std::max(1U, totalTasks));
    }

    // ---- per-split KV tile delimiters (empty splits allowed for forced) ----
    if (withRanges && r.effSplits == 1 && !r.hasQPadding && a->head_dim == 128 && !a->is_local &&
        !a->has_softcap && a->q_capacity >= kQBlockRows) {
        auto* ranges = reinterpret_cast<Mxfp8FiaCoreRange*>(a->meta_out + planBytes);
        prefill_schedule::MakeRanges(*a, qLengths, kvLengths, totalTasks, ranges);
    }
    for (uint32_t s = 0; s < r.effSplits; ++s) {
        splits[s].kv_begin = s;
        splits[s].kv_end = s + 1;
        splits[s].core_begin = s % activeCores;
        splits[s].core_end = activeCores;
        splits[s].reserved[0] = 0;
        splits[s].reserved[1] = 0;
        splits[s].reserved[2] = 0;
        splits[s].reserved[3] = 0;
    }

    // ---- combine descriptor: per-physical-Q-row, three aligned sections ----
    {
        const uint64_t cells = static_cast<uint64_t>(r.qLiveTotal) * a->num_heads_q * r.effSplits;
        const uint64_t rmSize = AlignUp64(cells * sizeof(float), kAlign);
        const uint64_t rsSize = AlignUp64(cells * sizeof(float), kAlign);
        const uint64_t poSize = AlignUp64(cells * static_cast<uint64_t>(a->head_dim_v) * sizeof(float), kAlign);
        combine->row_max_bytes = 0;
        combine->row_sum_bytes = rmSize;
        combine->partial_o_bytes = rmSize + rsSize;
        combine->row_max_size = rmSize;
        combine->row_sum_size = rsSize;
        combine->partial_o_size = poSize;
        combine->workspace_bytes = rmSize + rsSize + poSize;
        combine->row_max_s0 = a->num_heads_q * r.effSplits;
        combine->row_max_s1 = r.effSplits;
        combine->partial_o_s0 = a->num_heads_q * r.effSplits * a->head_dim_v;
        combine->partial_o_s1 = r.effSplits * a->head_dim_v;
        combine->partial_o_s2 = a->head_dim_v;
        combine->reserved[0] = 0;
    }

    // ---- header geometry/offsets, then the validity words LAST ----
    header->format_mode = kModeMxfp8Fwd;
    header->has_q_padding = r.hasQPadding;
    header->split_capacity = a->workspace_splits;
    header->layout = a->layout;
    header->packed = packed ? 1u : 0u;
    header->paged = a->page_size != 0 ? 1u : 0u;
    header->causal = a->causal;
    header->is_local = a->is_local;
    header->has_softcap = a->has_softcap;
    header->num_splits = r.effSplits;
    header->batch = batch;
    header->num_heads_q = a->num_heads_q;
    header->num_heads_kv = a->num_heads_kv;
    header->head_dim = a->head_dim;
    header->head_dim_v = a->head_dim_v;
    header->page_size = a->page_size;
    header->max_blocks = a->max_blocks;
    header->total_pages = a->total_pages;
    header->q_capacity = a->q_capacity;
    header->kv_capacity = a->kv_capacity;
    header->q_total_rows = a->q_total_rows;
    header->q_block_rows = kQBlockRows;
    header->kv_block_rows = kKvBlockRows;
    header->total_q_blocks = static_cast<uint32_t>(r.totalQBlocks);
    header->max_q_blocks = MxCeilDiv(a->q_capacity, kQBlockRows);
    header->total_tasks = totalTasks;
    header->block_dim = a->block_dim;
    header->active_cores = activeCores;
    header->combine_cores = combineCores;
    header->window_left = a->window_left;
    header->window_right = a->window_right;
    header->total_bytes = withRanges ? a->meta_capacity : planBytes;
    header->workspace_bytes = Mxfp8WorkspaceBytes(a->q_total_rows, a->num_heads_q, a->head_dim_v, a->workspace_splits);
    header->off_q_starts = Mxfp8OffsetQStarts(batch);
    header->off_q_lengths = Mxfp8OffsetQLengths(batch);
    header->off_kv_lengths = Mxfp8OffsetKvLengths(batch);
    header->off_qblock_prefix = Mxfp8OffsetQblockPrefix(batch);
    header->off_vscale_prefix = Mxfp8OffsetVscalePrefix(batch);
    header->off_kv_prefix = Mxfp8OffsetKvPrefix(batch);
    header->off_splits = Mxfp8OffsetSplits(batch);
    header->off_combine = Mxfp8OffsetCombine(batch, a->workspace_splits);

    // Validity marker words — written last so a partially aborted write is
    // never observable as a valid plan.
    header->magic = kMagic;
    header->abi_version = kAbiVersion;
    header->plan_valid = kPlanValid;
    return true;
}

// Transactional rejection:
//   - refresh (op_kind == kOpRefresh): write NOTHING. Every byte of the prior
//     valid plan, commit markers included, stays intact and remains fully
//     consumable — a captured graph keeps replaying the old plan.
//   - create (op_kind == kOpCreate or any unknown value): ZERO-FILL the plan
//     region the caller allocated for us (bounded by meta_capacity; at most
//     Mxfp8MetadataBytes), leaving a deterministic invalid plan
//     (magic=kMagicInvalid, plan_valid=0) instead of uninitialized garbage.
void RejectPlan(const Mxfp8MetadataArgs* a)
{
    if (a->meta_out == 0 || a->meta_capacity == 0) {
        return;
    }
    const uint64_t planBytes = Mxfp8MetadataBytes(a->batch, a->workspace_splits);
    const uint64_t n = std::min<uint64_t>(planBytes + Mxfp8FiaPlanExtra(a->block_dim), a->meta_capacity);
    std::memset(reinterpret_cast<void*>(a->meta_out), 0, n);
    AscendC::DataStoreBarrier();
}

} // namespace

__global__ __aicpu__ uint32_t ComputeMxfp8Metadata(void* args)
{
    const Mxfp8MetadataArgs* a = reinterpret_cast<const Mxfp8MetadataArgs*>(args);
    if (a == nullptr || a->meta_out == 0) {
        // Nothing addressable to write; nothing else we can do on device.
        // (Still return 0 — see the runtime-exception note above.)
        return 0;
    }
    const bool isRefresh = (a->op_kind == kOpRefresh);
    const ScanResult r = Scan(a);
    if (!r.ok) {
        if (isRefresh) {
            // Transactional refresh: prior plan stays byte-for-byte intact.
            return 0;
        }
        RejectPlan(a);
        return 0;
    }
    if (!WritePlan(a, r)) {
        // Mid-write re-validation abort (out-of-contract concurrent writers):
        // magic/plan_valid remain 0 from the memset, so the plan is invalid.
        AscendC::DataStoreBarrier();
        return 0;
    }
    // Make the AICPU writes visible to the AI Core launch on the same stream.
    AscendC::DataStoreBarrier();
    return 0;
}
