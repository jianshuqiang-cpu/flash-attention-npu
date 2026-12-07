// Copyright (c) 2026, Minghua Shen.
//
// Ascend 950 FA3 host validation, AICPU planning and MX forward launch.

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "../fa_aicpu_profile.hpp"
#include "acl/acl.h"
#define FLASH_ATTN_MXFP8_HOST_ONLY
#include "abi.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/impl/NPUGuardImpl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

using fa_mxfp8::CeilDiv64;
using fa_mxfp8::kDecodeMaxQ;
using fa_mxfp8::kLayoutBsnd;
using fa_mxfp8::kLayoutTnd;
using fa_mxfp8::kModeMxfp8Fwd;
using fa_mxfp8::kOpCreate;
using fa_mxfp8::kOpRefresh;
using fa_mxfp8::kQBlockRows;
using fa_mxfp8::Mxfp8FwdLaunchArgs;
using fa_mxfp8::Mxfp8MetadataArgs;
using fa_mxfp8::Mxfp8MetadataBytes;
using fa_mxfp8::Mxfp8WorkspaceBytes;
using fa3_profile::TensorPtr;

constexpr int64_t kIndexLimit = (int64_t{1} << 29) - 1; // FA4-native address-range bound

// The launch ABI reads E8M0 as raw bytes for either storage dtype.
#if __has_include(<c10/util/Float8_e8m0fnu.h>)
constexpr auto kNativeE8m0 = at::ScalarType::Float8_e8m0fnu;
#else
constexpr auto kNativeE8m0 = at::kByte;
#endif

// Public metadata can be prepared before the physical page pool is allocated.
constexpr uint32_t kUnknownTotalPages = std::numeric_limits<uint32_t>::max();

bool IsNpu(const at::Tensor& t)
{
    return t.device().type() == at::kPrivateUse1;
}

void CheckSameNpu(const at::Tensor& q, const at::Tensor& x, const char* name)
{
    TORCH_CHECK(IsNpu(x) && x.device() == q.device(), "FA3 MXFP8: ", name,
                " must be an NPU tensor on the query device");
}

void RecordStream(const at::Tensor& tensor, const c10::Stream& stream)
{
    if (tensor.numel() != 0) {
        tensor.record_stream(stream);
    }
}

void CheckNoGrad(const at::Tensor& x, const char* name)
{
    TORCH_CHECK(!x.requires_grad(), "FA3 MXFP8: ", name, " must not require grad (MXFP8 forward is inference-only)");
}

void CheckLengths(const at::Tensor& anchor, const std::optional<at::Tensor>& tensor, int64_t count, const char* name)
{
    if (!tensor)
        return;
    CheckSameNpu(anchor, *tensor, name);
    TORCH_CHECK(tensor->dim() == 1 && tensor->numel() == count && tensor->scalar_type() == at::kInt &&
                    tensor->stride(0) > 0,
                "MXFP8 ", name, " must be an int32 vector of length ", count);
}

void CheckKvLengths(const at::Tensor& anchor, int64_t batch, bool packed, bool paged,
                    const std::optional<at::Tensor>& cacheLen, const std::optional<at::Tensor>& cuSeqK,
                    const std::optional<at::Tensor>& usedQ, bool needsLengths = true)
{
    TORCH_CHECK(!needsLengths || cacheLen || cuSeqK, "MXFP8 requires cache_seqlens or cu_seqlens_k");
    TORCH_CHECK(!cuSeqK || (packed && !paged), "MXFP8 cu_seqlens_k requires dense packed KV");
    TORCH_CHECK(!usedQ || packed, "MXFP8 seqused_q requires packed queries");
    CheckLengths(anchor, cacheLen, batch, "cache_seqlens");
    CheckLengths(anchor, cuSeqK, batch + 1, "cu_seqlens_k");
    CheckLengths(anchor, usedQ, batch, "seqused_q");
}

// 64-bit capacity product with overflow detection.
int64_t CheckedMul(int64_t a, int64_t b, const char* what)
{
    TORCH_CHECK(a >= 0 && b >= 0, "FA3 MXFP8: ", what, " operands must be non-negative");
    if (b != 0 && a > std::numeric_limits<int64_t>::max() / b) {
        TORCH_CHECK(false, "FA3 MXFP8: ", what, " capacity product overflows int64");
    }
    return a * b;
}

// Element strides in the ABI have named fields. Unused higher strides are zero.
template <typename... Strides>
void FillStrides(const at::Tensor& t, Strides&... out)
{
    int64_t axis = 0;
    ((out = axis < t.dim() ? t.stride(axis) : 0, ++axis), ...);
}

struct FwdGeometry {
    uint32_t batch = 0;
    uint32_t headsQ = 0;
    uint32_t headsKv = 0;
    uint32_t headDim = 0;
    uint32_t headDimV = 0;
    uint32_t pageSize = 0; // 0 = dense
    uint32_t maxBlocks = 0;
    uint32_t totalPages = 0; // physical page capacity (paged)
    uint32_t qRows = 0;      // packed: total Q tokens; BSND: per-batch seqlen
    uint32_t qTotalRows = 0; // physical Q row bound: TND = packed total; BSND = B*S
    uint32_t qCapacity = 0;
    uint32_t kvCapacity = 0;
    uint32_t kBlocks = 0;      // physical pages (paged) else 0
    uint32_t vscaleChunks = 0; // dense V-scale chunk extent for bound checks
    uint32_t layout = kLayoutBsnd;
    bool packed = false;
    bool paged = false;
    bool causal = false;
    bool isLocal = false;
    bool hasSoftcap = false;
    uint32_t numSplits = 0;
    uint32_t splitCapacity = 0;
    bool returnLse = false;
    int64_t windowLeft = -1;
    int64_t windowRight = -1;
    double softmaxScale = 0.0;
    double softcap = 0.0;
    int64_t maxSeqlenQ = 0;
};

// Common E8M0-scale checks. `channels` is the expected size of the axis right
// before the last: D/64 for Q/K scales ([..., D/64, 2] — D128 ends [2,2],
// D192 ends [3,2]), D for V scales ([..., D, 2] — one E8M0 pair per output
// channel per 64-token group; the pair covers the group's two 32-token
// sub-blocks). The last dim is always the E8M0 pair.
void ValidateScaleCommon(const at::Tensor& scale, const char* name, const at::Tensor& q, int64_t channels)
{
    TORCH_CHECK(scale.dim() >= 2, "FA3 MXFP8: ", name, " must have rank >= 2");
    CheckSameNpu(q, scale, name);
    CheckNoGrad(scale, name);
    TORCH_CHECK(scale.scalar_type() == at::kByte || scale.scalar_type() == kNativeE8m0,
                "FA3 MXFP8: ", name, " must be E8M0 stored as torch.uint8 or torch.float8_e8m0fnu");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(scale.data_ptr()) % 2 == 0, "FA3 MXFP8: ", name,
                " must begin at an aligned E8M0 pair");
    TORCH_CHECK(scale.stride(-1) == 1 && scale.stride(-2) == 2, "FA3 MXFP8: ", name,
                " must store contiguous E8M0 pairs");
    for (int64_t axis = 0; axis < scale.dim() - 2; ++axis) {
        TORCH_CHECK(scale.stride(axis) % 2 == 0, "FA3 MXFP8: ", name,
                    " outer strides must be a whole number of E8M0 pairs");
    }
    TORCH_CHECK(scale.size(-1) == 2 && scale.size(-2) == channels, "FA3 MXFP8: ", name, " must end with [", channels,
                ", 2]");
}

// Q/K scale prefix must match the data tensor up to the head axis.
void ValidateQkScale(const at::Tensor& scale, const at::Tensor& data, const char* name, const at::Tensor& q,
                     uint32_t headDim)
{
    ValidateScaleCommon(scale, name, q, static_cast<int64_t>(headDim / 64));
    TORCH_CHECK(scale.dim() == data.dim() + 1, "FA3 MXFP8: ", name, " must replace the data dimension with [D/64, 2]");
    TORCH_CHECK(scale.size(-3) == data.size(-2), "FA3 MXFP8: ", name,
                " head axis must match the data tensor head count");
    for (int64_t i = 0; i < data.dim() - 2; ++i) {
        TORCH_CHECK(scale.size(i) == data.size(i), "FA3 MXFP8: ", name,
                    " prefix axes must match the data tensor up to the head axis");
    }
}

// A finite window bounds the union of visible keys across a short query.
// Include up to one page of alignment padding before deciding the workspace
// and launch sequence. Forced splits always retain their original capacity.
uint32_t SplitCapacity(uint32_t requested, uint32_t maxQ, uint32_t cores, int64_t left, int64_t right)
{
    if (requested != 0)
        return requested;
    if (maxQ > kDecodeMaxQ)
        return 1;
    if (left >= 0 && right >= 0) {
        constexpr uint64_t page = fa_mxfp8::kKvBlockRows;
        const uint64_t paddedWindow = static_cast<uint64_t>(left) + right + maxQ + page - 1;
        if (CeilDiv64(paddedWindow, page) < fa_mxfp8::kMinAutoSplitTiles) {
            return 1;
        }
    }
    return std::min(fa_mxfp8::kAutoSplits, cores);
}

FwdGeometry ParseAndValidate(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& qScale,
                             const at::Tensor& kScale, const at::Tensor& vScale,
                             const std::optional<at::Tensor>& cuSeqQ, const std::optional<at::Tensor>& pageTable,
                             const std::optional<at::Tensor>& schedulerMetadata, double softmaxScale, bool causal,
                             int64_t windowLeft, int64_t windowRight, double softcap, int64_t numSplits, bool returnLse,
                             int64_t maxSeqlenQ, int64_t layout, uint32_t blockDim)
{
    FwdGeometry g;
    TORCH_CHECK(IsNpu(q), "FA3 MXFP8: query must be on NPU");
    CheckSameNpu(q, k, "k_cache");
    CheckSameNpu(q, v, "v_cache");
    CheckSameNpu(q, qScale, "q_descale");
    CheckSameNpu(q, kScale, "k_descale");
    CheckSameNpu(q, vScale, "v_descale");
    CheckNoGrad(q, "query");
    CheckNoGrad(k, "k_cache");
    CheckNoGrad(v, "v_cache");
    CheckNoGrad(qScale, "q_descale");
    CheckNoGrad(kScale, "k_descale");
    CheckNoGrad(vScale, "v_descale");
    TORCH_CHECK(layout == kLayoutTnd || layout == kLayoutBsnd,
                "FA3 MXFP8: only BSND and TND query layouts are supported");
    g.layout = static_cast<uint32_t>(layout);
    g.packed = cuSeqQ.has_value();
    TORCH_CHECK(g.packed == (g.layout == kLayoutTnd), "FA3 MXFP8: cu_seqlens_q pins the layout to TND");

    const auto qDtype = q.scalar_type();
    TORCH_CHECK(qDtype == at::ScalarType::Float8_e4m3fn, "FA3 MXFP8: MXFP8 requires E4M3FN query (got ", qDtype, ")");
    TORCH_CHECK(k.scalar_type() == qDtype && v.scalar_type() == qDtype,
                "FA3 MXFP8: key and value must be E4M3FN like the query");

    TORCH_CHECK(q.dim() == (g.packed ? 3 : 4), "FA3 MXFP8: BSND query must be rank 4, "
                                               "TND query rank 3");
    TORCH_CHECK(k.dim() == v.dim(), "FA3 MXFP8: key and value must have the same rank");
    TORCH_CHECK(q.stride(-1) == 1, "FA3 MXFP8: query must have a contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "FA3 MXFP8: k_cache must have a contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "FA3 MXFP8: v_cache must have a contiguous last dimension");

    TORCH_CHECK(q.size(-2) > 0 && q.size(-2) <= kIndexLimit / 128 && k.size(-2) > 0 && k.size(-2) == v.size(-2) &&
                    k.size(-2) <= kIndexLimit / 128,
                "FA3 MXFP8: invalid query or KV head count");
    g.headsQ = static_cast<uint32_t>(q.size(-2));
    g.headDim = static_cast<uint32_t>(q.size(-1));
    TORCH_CHECK(g.headsQ > 0, "FA3 MXFP8: query head count must be positive");
    TORCH_CHECK(g.headDim == 128 || g.headDim == 192, "FA3 MXFP8: head dimension must be 128 or 192");
    TORCH_CHECK(v.size(-1) == static_cast<int64_t>(g.headDim) && k.size(-1) == static_cast<int64_t>(g.headDim),
                "FA3 MXFP8: Dq = Dk = Dv required for MXFP8");
    g.headDimV = g.headDim;
    g.headsKv = static_cast<uint32_t>(k.size(-2));
    TORCH_CHECK(g.headsKv > 0, "FA3 MXFP8: KV head count must be positive");
    TORCH_CHECK(g.headsQ % g.headsKv == 0, "FA3 MXFP8: Hq must be divisible by Hkv");

    g.paged = pageTable.has_value();
    if (g.paged) {
        TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "FA3 MXFP8: paged KV caches must be rank 4 [P, page_size, Hkv, D]");
        TORCH_CHECK(k.size(1) == v.size(1) && k.size(1) == 128, "FA3 MXFP8: MXFP8 paged KV requires page_size 128");
        g.pageSize = static_cast<uint32_t>(k.size(1));
        TORCH_CHECK(k.size(0) == v.size(0) && k.size(0) > 0 && k.size(0) <= kIndexLimit,
                    "FA3 MXFP8: K and V must share a positive page count");
        g.kBlocks = g.totalPages = static_cast<uint32_t>(k.size(0));
    } else if (g.packed) {
        TORCH_CHECK(k.dim() == 3 && v.dim() == 3,
                    "FA3 MXFP8: TND dense KV caches must be rank 3 [total_tokens, Hkv, D]");
        TORCH_CHECK(k.size(0) == v.size(0) && k.size(0) <= kIndexLimit,
                    "FA3 MXFP8: K and V must share a valid token count");
    } else {
        TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "FA3 MXFP8: BSND dense KV caches must be rank 4 [B, S, Hkv, D]");
    }

    if (g.paged) {
        const auto& table = *pageTable;
        CheckSameNpu(q, table, "page_table");
        TORCH_CHECK(table.dim() == 2 && table.size(1) > 0 && table.size(1) <= kIndexLimit / 128,
                    "FA3 MXFP8: invalid page table geometry");
        g.maxBlocks = static_cast<uint32_t>(table.size(1));
    }
    TORCH_CHECK(q.size(0) <= kIndexLimit && (g.packed || (q.size(1) <= kIndexLimit &&
                                                          CheckedMul(q.size(0), q.size(1), "B * S") <= kIndexLimit)),
                "FA3 MXFP8: query row count out of range");
    if (!g.paged && !g.packed) {
        TORCH_CHECK(k.size(0) == q.size(0) && v.size(0) == q.size(0) && k.size(1) == v.size(1) &&
                        k.size(1) <= kIndexLimit,
                    "FA3 MXFP8: Dense K and V must share valid batch and token dimensions");
    }

    // Batch and capacities (static; live lengths are validated by the AICPU).
    if (g.packed) {
        const auto& cuQ = *cuSeqQ;
        CheckSameNpu(q, cuQ, "cu_seqlens_q");
        TORCH_CHECK(cuQ.dim() == 1 && cuQ.numel() >= 2 && cuQ.numel() <= kIndexLimit + 1 &&
                        cuQ.scalar_type() == at::kInt && cuQ.stride(0) > 0,
                    "FA3 MXFP8: cu_seqlens_q must be an int32 tensor with positive stride and "
                    "batch + 1 elements");
        g.batch = static_cast<uint32_t>(cuQ.numel() - 1);
        g.qRows = static_cast<uint32_t>(q.size(0));
        g.qTotalRows = g.qRows;
        TORCH_CHECK(maxSeqlenQ >= 0 && maxSeqlenQ <= kIndexLimit,
                    "FA3 MXFP8: max_seqlen_q is outside the supported range");
        g.maxSeqlenQ = maxSeqlenQ;
        g.qCapacity = static_cast<uint32_t>(maxSeqlenQ);
        TORCH_CHECK(g.qRows <= CheckedMul(static_cast<int64_t>(g.batch), maxSeqlenQ, "batch * max_seqlen_q"),
                    "FA3 MXFP8: packed Q contains more tokens than batch * max_seqlen_q");
        g.kvCapacity = g.paged ? g.maxBlocks * 128 : static_cast<uint32_t>(k.size(0));
    } else {
        g.batch = static_cast<uint32_t>(q.size(0));
        g.qRows = static_cast<uint32_t>(q.size(1));
        g.qCapacity = g.qRows;
        g.qTotalRows = static_cast<uint32_t>(CheckedMul(q.size(0), q.size(1), "B * S"));
        g.kvCapacity = g.paged ? g.maxBlocks * 128 : static_cast<uint32_t>(k.size(1));
    }
    TORCH_CHECK(g.batch > 0 && g.batch <= kIndexLimit, "FA3 MXFP8: batch size out of range");
    TORCH_CHECK(g.qCapacity <= kIndexLimit, "FA3 MXFP8: query capacity out of range");
    if (g.paged) {
        const auto& pt = *pageTable;
        TORCH_CHECK(pt.dim() == 2 && pt.size(0) == static_cast<int64_t>(g.batch) && pt.scalar_type() == at::kInt &&
                        pt.is_contiguous(),
                    "FA3 MXFP8: page_table must be a contiguous int32 tensor of "
                    "shape [batch, max_blocks]");
    }

    // Scale pairing.
    ValidateQkScale(qScale, q, "q_descale", q, g.headDim);
    ValidateQkScale(kScale, k, "k_descale", q, g.headDim);
    if (g.paged) {
        // [P, page_size/64, Hkv, D, 2] — addressed by the same physical page id
        // as K/V; the trailing pair covers the two 32-token sub-blocks.
        TORCH_CHECK(vScale.dim() == 5 && vScale.size(0) == k.size(0) && vScale.size(1) == 2 &&
                        vScale.size(2) == static_cast<int64_t>(g.headsKv) &&
                        vScale.size(3) == static_cast<int64_t>(g.headDim) && vScale.size(4) == 2,
                    "FA3 MXFP8: paged v_descale must be [P, page_size/64, Hkv, D, 2]");
        ValidateScaleCommon(vScale, "v_descale", q, static_cast<int64_t>(g.headDim));
        g.vscaleChunks = 0; // page-id addressing
    } else if (g.packed) {
        // [total_64chunks, Hkv, D, 2] with per-sequence 64-token-aligned starts.
        TORCH_CHECK(vScale.dim() == 4 && vScale.size(1) == static_cast<int64_t>(g.headsKv) &&
                        vScale.size(2) == static_cast<int64_t>(g.headDim) && vScale.size(3) == 2,
                    "FA3 MXFP8: packed v_descale must be [chunks, Hkv, D, 2]");
        ValidateScaleCommon(vScale, "v_descale", q, static_cast<int64_t>(g.headDim));
        const int64_t minChunks = CeilDiv64(k.size(0), 64);
        TORCH_CHECK(vScale.size(0) >= minChunks, "FA3 MXFP8: packed v_descale must cover ceil(total_kv/64) chunks");
        g.vscaleChunks = static_cast<uint32_t>(vScale.size(0));
    } else {
        // [B, >=ceil(S/64), Hkv, D, 2].
        TORCH_CHECK(vScale.dim() == 5 && vScale.size(0) == static_cast<int64_t>(g.batch) &&
                        vScale.size(2) == static_cast<int64_t>(g.headsKv) &&
                        vScale.size(3) == static_cast<int64_t>(g.headDim) && vScale.size(4) == 2,
                    "FA3 MXFP8: BSND v_descale must be [B, >=ceil(S/64), Hkv, D, 2]");
        ValidateScaleCommon(vScale, "v_descale", q, static_cast<int64_t>(g.headDim));
        const int64_t minChunks = CeilDiv64(k.size(1), 64);
        TORCH_CHECK(vScale.size(1) >= minChunks, "FA3 MXFP8: BSND v_descale must cover ceil(S/64) chunks per batch");
        g.vscaleChunks = static_cast<uint32_t>(vScale.size(1));
    }

    // Consume an explicit scheduler plan, including a plain tensor copy.
    if (schedulerMetadata.has_value()) {
        const auto& md = *schedulerMetadata;
        TORCH_CHECK(md.scalar_type() == at::kByte && md.is_contiguous() && IsNpu(md) && md.device() == q.device(),
                    "FA3 MXFP8: scheduler_metadata must be a contiguous uint8 NPU tensor");
        TORCH_CHECK(md.dim() == 2 && md.size(1) == fa_mxfp8::kAlign &&
                        reinterpret_cast<uintptr_t>(md.data_ptr()) % fa_mxfp8::kAlign == 0,
                    "FA3 MXFP8: scheduler_metadata has the wrong size for this "
                    "batch (prepare it for this configuration)");
        const int64_t fixedBytes = static_cast<int64_t>(Mxfp8MetadataBytes(g.batch, 0));
        int64_t slotBytes = md.numel() - fixedBytes;
        constexpr int64_t stride = sizeof(fa_mxfp8::Mxfp8SplitDescriptor);
        if (slotBytes > static_cast<int64_t>(blockDim) * stride) {
            slotBytes -= static_cast<int64_t>(fa_mxfp8::Mxfp8FiaPlanExtra(blockDim));
        }
        TORCH_CHECK(slotBytes >= stride && slotBytes <= blockDim * stride && slotBytes % stride == 0,
                    "FA3 MXFP8: invalid scheduler_metadata size for this batch");
        g.splitCapacity = static_cast<uint32_t>(slotBytes / stride);
    }

    // Scalar parameters. num_splits accepts 0 (auto), 1, and forced counts up
    // to the device core count.
    TORCH_CHECK(std::isfinite(softmaxScale), "FA3 MXFP8: softmax_scale must be finite");
    TORCH_CHECK(std::isfinite(softcap) && softcap >= 0.0, "FA3 MXFP8: softcap must be a finite non-negative value");
    TORCH_CHECK(numSplits >= 0 && numSplits <= static_cast<int64_t>(blockDim),
                "FA3 MXFP8: num_splits must be in [0, device_core_count]");
    g.causal = causal;
    g.windowLeft = windowLeft < 0 ? -1 : std::min(windowLeft, kIndexLimit);
    g.windowRight = causal ? 0 : (windowRight < 0 ? -1 : std::min(windowRight, kIndexLimit));
    g.isLocal = g.windowLeft >= 0 || (!causal && g.windowRight >= 0);
    g.hasSoftcap = softcap > 0.0;
    g.numSplits = static_cast<uint32_t>(numSplits);
    if (!schedulerMetadata)
        g.splitCapacity = SplitCapacity(g.numSplits, g.qCapacity, blockDim, g.windowLeft, g.windowRight);
    TORCH_CHECK(g.numSplits <= g.splitCapacity, "FA3 MXFP8: num_splits exceeds the prepared plan capacity");
    g.returnLse = returnLse;
    g.softmaxScale = softmaxScale;
    g.softcap = softcap;
    return g;
}

uint64_t WorkspaceBytes(const FwdGeometry& g)
{
    const uint32_t splits = g.splitCapacity;
    if (splits <= 1) {
        return 0;
    }
    const int64_t headSplits = CheckedMul(g.headsQ, splits, "query heads * splits");
    const int64_t cells = CheckedMul(g.qTotalRows, headSplits, "query rows * head-splits");
    const int64_t payload = CheckedMul(cells, (g.headDimV + 2) * sizeof(float), "split workspace");
    TORCH_CHECK(payload <= std::numeric_limits<int64_t>::max() - 3 * fa_mxfp8::kAlign,
                "FA3 MXFP8: split workspace alignment exceeds the size limit");
    return Mxfp8WorkspaceBytes(g.qTotalRows, g.headsQ, g.headDimV, splits);
}

Mxfp8MetadataArgs MakeMetadataArgs(const FwdGeometry& g, const std::optional<at::Tensor>& cuSeqQ,
                                   const std::optional<at::Tensor>& cacheLen, const std::optional<at::Tensor>& cuSeqK,
                                   const std::optional<at::Tensor>& usedQ, uint64_t metaOut, uint64_t metaCapacity,
                                   uint64_t workspaceCapacity, uint32_t blockDim)
{
    Mxfp8MetadataArgs args{};
    args.cu_seqlens_q = cuSeqQ.has_value() ? reinterpret_cast<uint64_t>(cuSeqQ->data_ptr()) : 0;
    args.cu_seqlens_q_stride = cuSeqQ.has_value() ? cuSeqQ->stride(0) : 0;
    args.cache_seqlens = cacheLen ? reinterpret_cast<uint64_t>(cacheLen->data_ptr()) : 0;
    args.cache_seqlens_stride = cacheLen ? cacheLen->stride(0) : 0;
    args.cu_seqlens_k = cuSeqK ? reinterpret_cast<uint64_t>(cuSeqK->data_ptr()) : 0;
    args.cu_seqlens_k_stride = cuSeqK ? cuSeqK->stride(0) : 0;
    args.seqused_q = usedQ ? reinterpret_cast<uint64_t>(usedQ->data_ptr()) : 0;
    args.seqused_q_stride = usedQ ? usedQ->stride(0) : 0;
    args.meta_out = metaOut;
    args.batch = g.batch;
    args.num_heads_q = g.headsQ;
    args.num_heads_kv = g.headsKv;
    args.head_dim = g.headDim;
    args.head_dim_v = g.headDimV;
    args.page_size = g.pageSize;
    args.max_blocks = g.maxBlocks;
    args.total_pages = g.totalPages;
    args.q_capacity = g.qCapacity;
    args.kv_capacity = g.kvCapacity;
    args.q_total_rows = g.qTotalRows;
    args.q_rows = g.packed ? 0 : g.qRows;
    args.packed = g.packed;
    args.causal = g.causal;
    args.is_local = g.isLocal;
    args.has_softcap = g.hasSoftcap;
    args.window_left = g.windowLeft;
    args.window_right = g.windowRight;
    args.num_splits = g.numSplits;
    args.workspace_splits = g.splitCapacity;
    args.block_dim = blockDim;
    args.layout = g.layout;
    args.meta_capacity = metaCapacity;
    args.workspace_capacity = workspaceCapacity;
    return args;
}

fa3_profile::TensorInfo MetadataProfile(const Mxfp8MetadataArgs& args, const at::Tensor& plan,
                                       const std::optional<at::Tensor>& cuSeqQ,
                                       const std::optional<at::Tensor>& cacheLen,
                                       const std::optional<at::Tensor>& cuSeqK,
                                       const std::optional<at::Tensor>& usedQ)
{
    return fa3_profile::TensorInfo(
        "ComputeMxfp8Metadata",
        {{"cu_seqlens_q", TensorPtr(cuSeqQ)}, {"cu_seqlens_k", TensorPtr(cuSeqK)}, {"seqused_q", TensorPtr(usedQ)},
         {"cache_seqlens", TensorPtr(cacheLen)}},
        {&plan}, [&](std::ostream& fields) {
            fields << "\"quant_mode\":\"mxfp8\",\"batch_size\":" << args.batch
                   << ",\"max_seqlen_q\":" << args.q_capacity << ",\"max_seqlen_k\":" << args.kv_capacity
                   << ",\"num_heads_q\":" << args.num_heads_q << ",\"num_heads_kv\":" << args.num_heads_kv
                   << ",\"headdim\":" << args.head_dim << ",\"causal\":" << static_cast<bool>(args.causal)
                   << ",\"window_size\":[" << args.window_left << ',' << args.window_right << ']'
                   << ",\"has_softcap\":" << static_cast<bool>(args.has_softcap)
                   << ",\"num_splits\":" << args.num_splits;
            if (args.page_size != 0) {
                fields << ",\"page_size\":" << args.page_size;
            }
        });
}

Mxfp8FwdLaunchArgs MakeLaunchArgs(const FwdGeometry& g, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                  const at::Tensor& qScale, const at::Tensor& kScale, const at::Tensor& vScale,
                                  const at::Tensor& out, const at::Tensor& lse,
                                  const std::optional<at::Tensor>& pageTable, const at::Tensor& metadata,
                                  const at::Tensor& workspace, uint32_t blockDim, uint32_t launchCores)
{
    Mxfp8FwdLaunchArgs args{};
    args.q = reinterpret_cast<uint64_t>(q.data_ptr());
    args.k = reinterpret_cast<uint64_t>(k.data_ptr());
    args.v = reinterpret_cast<uint64_t>(v.data_ptr());
    args.q_scale = reinterpret_cast<uint64_t>(qScale.data_ptr());
    args.k_scale = reinterpret_cast<uint64_t>(kScale.data_ptr());
    args.v_scale = reinterpret_cast<uint64_t>(vScale.data_ptr());
    args.out = reinterpret_cast<uint64_t>(out.data_ptr());
    args.lse = g.returnLse ? reinterpret_cast<uint64_t>(lse.data_ptr()) : 0;
    args.page_table = pageTable.has_value() ? reinterpret_cast<uint64_t>(pageTable->data_ptr()) : 0;
    args.page_table_s0 = pageTable.has_value() ? pageTable->stride(0) : 0;
    args.page_table_s1 = pageTable.has_value() ? pageTable->stride(1) : 0;
    args.metadata = reinterpret_cast<uint64_t>(metadata.data_ptr());
    args.workspace = workspace.numel() > 0 ? reinterpret_cast<uint64_t>(workspace.data_ptr()) : 0;
    FillStrides(q, args.q_s0, args.q_s1, args.q_s2, args.q_s3);
    FillStrides(k, args.k_s0, args.k_s1, args.k_s2, args.k_s3);
    FillStrides(v, args.v_s0, args.v_s1, args.v_s2, args.v_s3);
    FillStrides(qScale, args.qscale_s0, args.qscale_s1, args.qscale_s2, args.qscale_s3, args.qscale_s4);
    FillStrides(kScale, args.kscale_s0, args.kscale_s1, args.kscale_s2, args.kscale_s3, args.kscale_s4);
    FillStrides(vScale, args.vscale_s0, args.vscale_s1, args.vscale_s2, args.vscale_s3, args.vscale_s4);
    args.batch = g.batch;
    args.num_heads_q = g.headsQ;
    args.num_heads_kv = g.headsKv;
    args.head_dim = g.headDim;
    args.head_dim_v = g.headDimV;
    args.page_size = g.pageSize;
    args.max_blocks = g.maxBlocks;
    args.q_rows = g.qRows;
    args.q_total_rows = g.qTotalRows;
    args.q_capacity = g.qCapacity;
    args.kv_capacity = g.kvCapacity;
    args.k_blocks = g.kBlocks;
    args.vscale_chunks = g.vscaleChunks;
    args.layout = g.layout;
    args.mode = kModeMxfp8Fwd;
    args.num_splits = g.numSplits;
    args.split_capacity = g.splitCapacity;
    args.return_lse = g.returnLse;
    args.window_left = g.windowLeft;
    args.window_right = g.windowRight;
    args.causal = g.causal;
    args.is_local = g.isLocal;
    args.has_softcap = g.hasSoftcap;
    args.softmax_scale = static_cast<float>(g.softmaxScale);
    args.softcap = static_cast<float>(g.softcap);
    args.block_dim = blockDim;
    args.launch_cores = launchCores;
    args.has_fia_ranges = static_cast<uint64_t>(metadata.numel()) ==
        Mxfp8MetadataBytes(g.batch, g.splitCapacity) + fa_mxfp8::Mxfp8FiaPlanExtra(blockDim);
    return args;
}

// Static launch blockDim: tasks_static x cores bound, covering the split task
// grid too. Every core consults the plan for its own tasks (live grid can be
// smaller; the static bound must never under-cover it — guaranteed because
// live q <= qCapacity per sequence and effSplits <= workspace_splits).
uint32_t StaticLaunchCores(const FwdGeometry& g, uint32_t deviceCores)
{
    const uint32_t splitsStatic = g.splitCapacity;
    const uint64_t qBlocks = std::max<uint64_t>(1, CeilDiv64(g.qCapacity, kQBlockRows));
    uint64_t tasksPerSequence = g.headsQ * qBlocks;
    if (fa_mxfp8::MxGroupedDecode(g.headDim, g.qCapacity, g.headsQ, g.headsKv)) {
        tasksPerSequence = fa_mxfp8::MxDecodeGrid(g.qCapacity, g.headsQ, g.headsKv).tasksPerSequence;
    }
    const uint64_t tasks = g.batch * tasksPerSequence * splitsStatic;
    return static_cast<uint32_t>(std::min<uint64_t>(deviceCores, std::max<uint64_t>(1, tasks)));
}

} // namespace

// ---------------------------------------------------------------------------
// get_scheduler_metadata: create a plan (out=None) or refresh one in place
// (out=md). Live lengths are read and validated by the AICPU on the current
// stream; no D2H.
// ---------------------------------------------------------------------------
at::Tensor mxfp8_get_scheduler_metadata(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenK, int64_t numHeadsQ,
                                        int64_t numHeadsKv, int64_t headDim, const std::optional<at::Tensor>& cacheLen,
                                        int64_t headDimV, const std::optional<at::Tensor>& cuSeqQ,
                                        const std::optional<int64_t>& pageSize,
                                        const std::optional<int64_t>& totalPages, bool causal, int64_t windowLeft,
                                        int64_t windowRight, bool hasSoftcap, int64_t numSplits,
                                        const std::optional<at::Tensor>& out, int64_t layout,
                                        const std::optional<at::Tensor>& cuSeqK, const std::optional<at::Tensor>& usedQ)
{
    TORCH_CHECK(batchSize > 0 && batchSize <= kIndexLimit, "FA3 MXFP8: batch size out of range");
    TORCH_CHECK(numHeadsQ > 0 && numHeadsQ <= kIndexLimit / 128 && numHeadsKv > 0 && numHeadsKv <= kIndexLimit / 128,
                "FA3 MXFP8: head counts out of range");
    TORCH_CHECK(numHeadsQ % numHeadsKv == 0, "FA3 MXFP8: Hq must be divisible by Hkv");
    TORCH_CHECK(headDim == 128 || headDim == 192, "FA3 MXFP8: head dimension must be 128 or 192");
    TORCH_CHECK(headDimV == headDim, "FA3 MXFP8: MXFP8 requires Dq = Dk = Dv");
    TORCH_CHECK(maxSeqlenQ >= 0 && maxSeqlenQ <= kIndexLimit, "FA3 MXFP8: invalid query bound");
    TORCH_CHECK(CheckedMul(batchSize, maxSeqlenQ, "batch * max_seqlen_q") <= kIndexLimit,
                "FA3 MXFP8: query row bound out of range");
    TORCH_CHECK(maxSeqlenK >= 0 && maxSeqlenK <= kIndexLimit, "FA3 MXFP8: invalid KV bound");
    TORCH_CHECK(layout == kLayoutTnd || layout == kLayoutBsnd, "FA3 MXFP8: only BSND and TND layouts are supported");
    TORCH_CHECK(cacheLen || cuSeqK, "MXFP8 requires cache_seqlens or cu_seqlens_k");
    const at::Tensor& anchor = cacheLen ? *cacheLen : *cuSeqK;
    CheckKvLengths(anchor, batchSize, cuSeqQ.has_value(), pageSize.has_value(), cacheLen, cuSeqK, usedQ);
    const bool packed = cuSeqQ.has_value();
    TORCH_CHECK(packed == (layout == kLayoutTnd), "FA3 MXFP8: cu_seqlens_q pins the layout to TND");
    if (packed) {
        TORCH_CHECK(cuSeqQ->dim() == 1 && cuSeqQ->numel() == batchSize + 1 && cuSeqQ->scalar_type() == at::kInt &&
                        cuSeqQ->stride(0) > 0 && IsNpu(*cuSeqQ) && cuSeqQ->device() == anchor.device(),
                    "FA3 MXFP8: cu_seqlens_q must be an int32 NPU tensor with positive stride "
                    "with batch + 1 elements");
    }
    TORCH_CHECK(!pageSize.has_value() || pageSize.value() == 128, "FA3 MXFP8: MXFP8 paged KV requires page_size 128");
    TORCH_CHECK(!pageSize.has_value() || maxSeqlenK > 0, "FA3 MXFP8: paged MXFP8 requires a positive KV bound");
    TORCH_CHECK(!totalPages.has_value() || (pageSize.has_value() && *totalPages > 0 && *totalPages <= kIndexLimit),
                "FA3 MXFP8: total_pages must be a valid paged KV pool count");

    const c10::OptionalDeviceGuard guard(anchor.device());
    const uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(blockDim > 0, "FA3 MXFP8: device reports no AI cores");
    TORCH_CHECK(numSplits >= 0 && numSplits <= static_cast<int64_t>(blockDim),
                "FA3 MXFP8: num_splits must be in [0, device_core_count]");

    const uint32_t batch = static_cast<uint32_t>(batchSize);
    const int64_t left = windowLeft < 0 ? -1 : std::min(windowLeft, kIndexLimit);
    const int64_t right = causal ? 0 : (windowRight < 0 ? -1 : std::min(windowRight, kIndexLimit));
    uint32_t splitCapacity = SplitCapacity(numSplits, maxSeqlenQ, blockDim, left, right);
    // Keep older, wider auto-decode buffers reusable at the captured address.
    if (out && numSplits == 0 && splitCapacity == 1) {
        const uint32_t priorCapacity = SplitCapacity(0, maxSeqlenQ, blockDim, -1, -1);
        if (out->numel() == static_cast<int64_t>(Mxfp8MetadataBytes(batch, priorCapacity))) {
            splitCapacity = priorCapacity;
        }
    }
    const uint64_t legacyBytes = Mxfp8MetadataBytes(batch, splitCapacity);
    const bool prefill = headDim == 128 && maxSeqlenQ >= kQBlockRows && numSplits <= 1 && !hasSoftcap &&
                         windowLeft < 0 && (causal || windowRight < 0);
    const uint64_t planBytes = legacyBytes + (prefill ? fa_mxfp8::Mxfp8FiaPlanExtra(blockDim) : 0);

    at::Tensor plan;
    if (out.has_value()) {
        TORCH_CHECK(out->scalar_type() == at::kByte && out->is_contiguous() && IsNpu(*out) &&
                        out->device() == anchor.device(),
                    "FA3 MXFP8: out must be a contiguous uint8 NPU metadata buffer");
        TORCH_CHECK(out->dim() == 2 && out->size(1) == fa_mxfp8::kAlign &&
                        reinterpret_cast<uintptr_t>(out->data_ptr()) % fa_mxfp8::kAlign == 0 &&
                        (out->numel() == static_cast<int64_t>(planBytes) ||
                         out->numel() == static_cast<int64_t>(legacyBytes)),
                    "FA3 MXFP8: out metadata buffer has the wrong size for this "
                    "configuration (create a fresh plan for new geometry)");
        plan = *out;
    } else {
        plan = at::empty({static_cast<int64_t>(planBytes / fa_mxfp8::kAlign), fa_mxfp8::kAlign},
                         anchor.options().dtype(at::kByte));
    }

    FwdGeometry g;
    g.batch = batch;
    g.splitCapacity = splitCapacity;
    g.headsQ = static_cast<uint32_t>(numHeadsQ);
    g.headsKv = static_cast<uint32_t>(numHeadsKv);
    g.headDim = static_cast<uint32_t>(headDim);
    g.headDimV = static_cast<uint32_t>(headDimV);
    g.pageSize = pageSize.has_value() ? 128 : 0;
    g.maxBlocks =
        pageSize.has_value() ? static_cast<uint32_t>(std::min<int64_t>(CeilDiv64(maxSeqlenK, 128), kIndexLimit)) : 0;
    g.totalPages = pageSize.has_value() ? static_cast<uint32_t>(totalPages.value_or(kUnknownTotalPages)) : 0;
    g.qCapacity = static_cast<uint32_t>(maxSeqlenQ);
    g.qRows = g.qCapacity;
    g.qTotalRows = static_cast<uint32_t>(CheckedMul(batchSize, maxSeqlenQ, "batch * max_seqlen_q"));
    g.kvCapacity = pageSize.has_value() ? static_cast<uint32_t>(CheckedMul(g.maxBlocks, 128, "max_blocks * page_size"))
                                        : static_cast<uint32_t>(std::min<int64_t>(maxSeqlenK, kIndexLimit));
    g.packed = packed;
    g.causal = causal;
    g.hasSoftcap = hasSoftcap;
    g.windowLeft = left;
    g.windowRight = right;
    g.isLocal = g.windowLeft >= 0 || (!causal && g.windowRight >= 0);
    g.numSplits = static_cast<uint32_t>(numSplits);
    g.layout = static_cast<uint32_t>(layout);

    // The metadata API has no data tensors; the workspace capacity passed to
    // the AICPU is the static bound it will validate the plan against.
    const uint64_t wsBytes = WorkspaceBytes(g);

    const c10_npu::impl::NPUGuardImpl npuGuard;
    const c10::Stream stream = npuGuard.getStream(anchor.device());
    TORCH_CHECK(stream.device_type() == c10::DeviceType::PrivateUse1, "FA3 MXFP8: unexpected current stream device ",
                stream.device());
    const auto handle = c10_npu::NPUStream(stream).stream(false);
    Mxfp8MetadataArgs metaArgs = MakeMetadataArgs(
        g, cuSeqQ, cacheLen, cuSeqK, usedQ, reinterpret_cast<uint64_t>(plan.data_ptr()), plan.numel(), wsBytes, blockDim);
    // Transactional refresh contract: out= refresh must leave
    // the prior valid plan byte-for-byte intact on rejection; create must
    // leave a deterministic invalid plan.
    metaArgs.op_kind = out.has_value() ? kOpRefresh : kOpCreate;
    auto profile = MetadataProfile(metaArgs, plan, cuSeqQ, cacheLen, cuSeqK, usedQ);
    auto metadataTask = [handle, metaArgs, profile = std::move(profile)]() mutable -> int {
        fa3_profile::LaunchAicpuWithProfile(profile, [&] {
            fa_mxfp8::mxfp8_launch_metadata(handle, metaArgs);
        });
        return 0;
    };
    RecordStream(plan, stream);
    if (cacheLen)
        RecordStream(*cacheLen, stream);
    if (cuSeqK)
        RecordStream(*cuSeqK, stream);
    if (usedQ)
        RecordStream(*usedQ, stream);
    if (cuSeqQ.has_value()) {
        RecordStream(*cuSeqQ, stream);
    }
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_mxfp8_metadata", metadataTask);
    return plan;
}

// ---------------------------------------------------------------------------
// Forward: plan create (metadata=None) or consume (metadata given), then the
// AI Core launch. No device data is ever read back to the host.
// ---------------------------------------------------------------------------
template <bool PairedQueryHeads>
std::vector<at::Tensor>
mxfp8_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& qScale,
          const at::Tensor& kScale, const at::Tensor& vScale, const std::optional<at::Tensor>& cuSeqQ,
          const std::optional<at::Tensor>& cacheLen, const std::optional<at::Tensor>& pageTable,
          const std::optional<at::Tensor>& schedulerMetadata, double softmaxScale, bool causal, int64_t windowLeft,
          int64_t windowRight, double softcap, int64_t numSplits, bool returnLse, int64_t maxSeqlenQ, int64_t layout,
          const std::optional<at::Tensor>& cuSeqK, const std::optional<at::Tensor>& usedQ, int64_t maxSeqlenK)
{
    if constexpr (PairedQueryHeads) {
        TORCH_CHECK(fa_mxfp8::mxfp8_has_fusion_layout(),
                    "mxfp8_paired_q requires the CANN ops-transformer arch35 MXFP8 device headers at build time");
    }
    const c10::OptionalDeviceGuard guard(q.device());
    const uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(blockDim > 0, "FA3 MXFP8: device reports no AI cores");
    FwdGeometry g =
        ParseAndValidate(q, k, v, qScale, kScale, vScale, cuSeqQ, pageTable, schedulerMetadata, softmaxScale, causal,
                         windowLeft, windowRight, softcap, numSplits, returnLse, maxSeqlenQ, layout, blockDim);

    CheckKvLengths(q, g.batch, g.packed, g.paged, cacheLen, cuSeqK, usedQ, !schedulerMetadata);
    TORCH_CHECK(maxSeqlenK >= 0 && maxSeqlenK <= kIndexLimit, "MXFP8 invalid max_seqlen_k");
    const c10_npu::impl::NPUGuardImpl npuGuard;
    const c10::Stream stream = npuGuard.getStream(q.device());
    TORCH_CHECK(stream.device_type() == c10::DeviceType::PrivateUse1, "FA3 MXFP8: unexpected current stream device ",
                stream.device());
    const auto handle = c10_npu::NPUStream(stream).stream(false);

    // Outputs. Empty packed queries short-circuit: O is [0, Hq, D], LSE [Hq, 0].
    at::Tensor outTensor = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    const std::vector<int64_t> lseShape =
        g.returnLse
            ? (g.packed
                   ? std::vector<int64_t>{static_cast<int64_t>(g.headsQ), q.size(0)}
                   : std::vector<int64_t>{static_cast<int64_t>(g.batch), static_cast<int64_t>(g.headsQ), q.size(1)})
            : std::vector<int64_t>{0};
    at::Tensor lseTensor = at::empty(lseShape, q.options().dtype(at::kFloat));

    if (g.qRows == 0) {
        return {outTensor, lseTensor};
    }

    // Plan buffer: allocate + AICPU plan on this stream, or consume the
    // caller's buffer (static size checked; content consumed on device).
    const bool createPlan = !schedulerMetadata.has_value();
    const uint64_t planBytes = Mxfp8MetadataBytes(g.batch, g.splitCapacity) +
        (PairedQueryHeads ? fa_mxfp8::Mxfp8FiaPlanExtra(blockDim) : 0);
    at::Tensor metadata =
        createPlan ? at::empty({static_cast<int64_t>(planBytes)}, q.options().dtype(at::kByte)) : *schedulerMetadata;

    // The combine descriptor uses the actual live rows. The packed tensor's
    // physical row count bounds the workspace, including for explicit plans.
    const uint64_t workspaceBytes = WorkspaceBytes(g);
    const uint32_t cores = StaticLaunchCores(g, blockDim);
    at::Tensor workspace = at::empty({static_cast<int64_t>(workspaceBytes)}, q.options().dtype(at::kByte));
    Mxfp8MetadataArgs metaArgs =
        MakeMetadataArgs(g, cuSeqQ, cacheLen, cuSeqK, usedQ, reinterpret_cast<uint64_t>(metadata.data_ptr()), planBytes,
                         workspaceBytes, blockDim);
    // The AICPU only ever launches here for a fresh plan (createPlan); a
    // caller-provided metadata buffer is consumed as-is.
    metaArgs.op_kind = kOpCreate;
    metaArgs.kv_capacity = std::min<int64_t>(metaArgs.kv_capacity, maxSeqlenK);

    Mxfp8FwdLaunchArgs launchArgs = MakeLaunchArgs(g, q, k, v, qScale, kScale, vScale, outTensor, lseTensor, pageTable,
                                                   metadata, workspace, blockDim, cores);

    const auto* lse = g.returnLse ? &lseTensor : nullptr;
    fa3_profile::TensorInfo profile(
        "forward",
        {{"q", &q}, {g.paged ? "k_cache" : "k", &k}, {g.paged ? "v_cache" : "v", &v},
         {"cu_seqlens_q", TensorPtr(cuSeqQ)}, {"cu_seqlens_k", TensorPtr(cuSeqK)}, {"seqused_q", TensorPtr(usedQ)},
         {"cache_seqlens", TensorPtr(cacheLen)}, {"page_table", TensorPtr(pageTable)},
         {"q_descale", &qScale}, {"k_descale", &kScale}, {"v_descale", &vScale},
         {"scheduler_metadata", TensorPtr(schedulerMetadata)}},
        {&outTensor, lse}, [&](std::ostream& fields) {
            fields << "\"quant_mode\":\"" << (PairedQueryHeads ? "mxfp8_paired_q" : "mxfp8")
                   << "\",\"softmax_scale\":";
            fa3_profile::WriteFloat(fields, launchArgs.softmax_scale);
            fields << ",\"causal\":" << causal << ",\"window_size\":[" << windowLeft << ',' << windowRight
                   << "],\"softcap\":";
            fa3_profile::WriteFloat(fields, launchArgs.softcap);
            fields << ",\"num_splits\":" << numSplits << ",\"return_softmax_lse\":" << returnLse
                   << ",\"max_seqlen_q\":" << maxSeqlenQ << ",\"max_seqlen_k\":" << maxSeqlenK;
        });
    auto metadataProfile = createPlan ? MetadataProfile(metaArgs, metadata, cuSeqQ, cacheLen, cuSeqK, usedQ)
                                      : fa3_profile::TensorInfo{};
    // Only plans that can contain multiple splits need a merge launch.
    const bool launchMerge = g.splitCapacity > 1;
    auto mergeProfile = launchMerge ? fa3_profile::TensorInfo({&metadata, &workspace}, {&outTensor, lse})
                                    : fa3_profile::TensorInfo{};
    auto launch = [handle, createPlan, metaArgs, cores, launchArgs, launchMerge, profile = std::move(profile),
                   metadataProfile = std::move(metadataProfile), mergeProfile = std::move(mergeProfile)]() mutable -> int {
        if (createPlan) {
            fa3_profile::LaunchAicpuWithProfile(metadataProfile, [&] {
                fa_mxfp8::mxfp8_launch_metadata(handle, metaArgs);
            });
        }
        profile(handle, cores, [&] {
            fa_mxfp8::mxfp8_launch_forward(handle, cores, launchArgs, PairedQueryHeads);
        });
        if (launchMerge) {
            mergeProfile(handle, launchArgs.block_dim, [&] {
                fa_mxfp8::mxfp8_launch_merge(handle, launchArgs);
            });
        }
        return 0;
    };
    // Record every buffer before enqueue. If the second launch fails, the
    // stream still owns the inputs already passed to the AICPU.
    const at::Tensor* const tensors[] = {&q, &k, &v, &qScale, &kScale, &vScale, &outTensor, &metadata, &workspace};
    for (const auto* t : tensors) {
        RecordStream(*t, stream);
    }
    if (cacheLen)
        RecordStream(*cacheLen, stream);
    if (cuSeqK)
        RecordStream(*cuSeqK, stream);
    if (usedQ)
        RecordStream(*usedQ, stream);
    if (cuSeqQ.has_value()) {
        RecordStream(*cuSeqQ, stream);
    }
    if (pageTable.has_value()) {
        RecordStream(*pageTable, stream);
    }
    if (g.returnLse) {
        RecordStream(lseTensor, stream);
    }
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_mxfp8_fwd", launch);
    return {outTensor, lseTensor};
}

void RegisterMxfp8(pybind11::module_& m)
{
    m.attr("_mxfp8_supports_e8m0_scale") = kNativeE8m0 != at::kByte;
    m.def("mxfp8_fwd", &mxfp8_fwd<false>, "MXFP8 attention forward");
    m.def("mxfp8_fwd_512", &mxfp8_fwd<false>, "MXFP8 attention forward with 512-token outer tiles");
    m.def("mxfp8_fwd_paired_q", &mxfp8_fwd<true>, "MXFP8 attention with the FIA prefill local-memory layout");
    m.def("mxfp8_get_scheduler_metadata", &mxfp8_get_scheduler_metadata, "Plan MXFP8 attention on AICPU");
}
