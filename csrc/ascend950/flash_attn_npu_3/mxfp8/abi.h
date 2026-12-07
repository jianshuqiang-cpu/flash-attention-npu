// Copyright (c) 2026, Minghua Shen.
// clang-format Language: Cpp
//
// Shared layout of the AICPU scheduler plan and AI Core launch arguments.
// Q/K scales follow channels. V scales follow tokens and use one E8M0 pair
// per output channel per 64 tokens.

#ifndef FLASH_ATTN_MXFP8_950_CSRC_ABI_H
#define FLASH_ATTN_MXFP8_950_CSRC_ABI_H

#include <cstdint>
#include <type_traits>

// aclrtStream is a void* handle; declaring it here keeps abi.h free of acl.h
// while remaining compatible with the acl.h typedef (identical redefinition).
typedef void* aclrtStream;

namespace fa_mxfp8 {

// ---------------------------------------------------------------------------
// Versioning and limits
// ---------------------------------------------------------------------------
constexpr uint32_t kAbiVersion = 4;
constexpr uint32_t kMagic = 0x4D584646u; // "MXFF"
constexpr uint32_t kMagicInvalid = 0u;   // a rejected CREATE leaves magic=0 (zero-filled)
constexpr uint32_t kPlanValid = 1u;      // header.plan_valid when the plan is usable
constexpr uint32_t kOpCreate = 0u;       // Mxfp8MetadataArgs.op_kind: fresh plan
constexpr uint32_t kOpRefresh = 1u;      // Mxfp8MetadataArgs.op_kind: out= in-place refresh
constexpr uint32_t kAlign = 32;          // every plan/workspace array is 32B aligned
constexpr uint32_t kQBlockRows = 128;    // Q tile rows
constexpr uint32_t kKvBlockRows = 128;   // KV tile rows
constexpr uint32_t kGroupD = 32;         // MX group size along D
constexpr uint32_t kVGroupTokens = 64;   // tokens per pair of V-scale groups
constexpr uint32_t kDecodeMaxQ = 16;     // auto split only below this live Q
constexpr uint32_t kAutoSplits = 8;      // auto (num_splits=0) picks at most this
constexpr uint32_t kMinAutoSplitTiles = 2 * kAutoSplits;
// One scale fractal has 16 query lanes. Each token in a grouped Decode
// tile starts on that boundary, even for the last, short group of heads.
constexpr uint32_t kDecodeHeadShift = 4;
constexpr uint32_t kDecodeHeadsPerPack = 1U << kDecodeHeadShift;

// Format/mode codes.
constexpr uint32_t kModeMxfp8Fwd = 1;

// Layout codes (shared with Python dispatch; BNSD query is reserved/rejected).
constexpr uint32_t kLayoutTnd = 0;
constexpr uint32_t kLayoutBsnd = 1;
constexpr uint32_t kLayoutBnsd = 2;

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define FA3_MX_CONSTEXPR [ host, aicore ] constexpr
#else
#define FA3_MX_CONSTEXPR constexpr
#endif

FA3_MX_CONSTEXPR uint64_t AlignUp64(uint64_t v, uint64_t a)
{
    return (v + a - 1) / a * a;
}
FA3_MX_CONSTEXPR uint64_t CeilDiv64(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

FA3_MX_CONSTEXPR bool MxGroupedDecode(uint32_t dim, uint32_t qCapacity, uint32_t qHeads, uint32_t kvHeads)
{
    return dim == 192 && qCapacity > 0 && qCapacity <= kDecodeMaxQ && qHeads > kvHeads;
}

struct MxDecodeGrid {
    uint32_t queryCols, tokensPerTile, headsPerKv, packsPerKv, packsPerSequence, tasksPerSequence;

    FA3_MX_CONSTEXPR MxDecodeGrid(uint32_t qCapacity, uint32_t qHeads, uint32_t kvHeads)
        : queryCols(static_cast<uint32_t>(AlignUp64(qCapacity * kDecodeHeadsPerPack, 32))),
          tokensPerTile((queryCols < kQBlockRows ? queryCols : kQBlockRows) / kDecodeHeadsPerPack),
          headsPerKv(qHeads / kvHeads),
          packsPerKv(static_cast<uint32_t>(CeilDiv64(headsPerKv, kDecodeHeadsPerPack))),
          packsPerSequence(packsPerKv * kvHeads),
          tasksPerSequence(packsPerSequence * static_cast<uint32_t>(CeilDiv64(qCapacity, tokensPerTile)))
    {
        queryCols = tokensPerTile * kDecodeHeadsPerPack;
    }
};

struct MxKeyRange {
    uint32_t begin;
    uint32_t end;
};

// The query is aligned to the end of the KV sequence. Bounds are in tokens
// and the end is exclusive. Causal callers normalize windowRight to zero.
FA3_MX_CONSTEXPR MxKeyRange MxVisibleKeys(uint32_t queryStart, uint32_t rows, uint32_t qLen, uint32_t kvLen,
                                      int64_t windowLeft, int64_t windowRight)
{
    if (rows == 0) {
        return {0, 0};
    }
    const int64_t center = static_cast<int64_t>(queryStart) + kvLen - qLen;
    const int64_t first = windowLeft < 0 || windowLeft >= center ? 0 : center - windowLeft;
    int64_t last = kvLen;
    if (windowRight >= 0) {
        const int64_t lastCenter = center + rows - 1;
        if (windowRight < kvLen - lastCenter) {
            last = lastCenter + windowRight + 1;
            last = last < 0 ? 0 : (last > kvLen ? kvLen : last);
        }
    }
    return {static_cast<uint32_t>(first), static_cast<uint32_t>(last)};
}

// ---------------------------------------------------------------------------
// Split plan: one descriptor per split. kv_begin/kv_end carry the split-id
// delimiters [s, s+1): a task with t live KV tiles (t = ceil(kv_len /
// kKvBlockRows)) covers, for split s, the tile range
// [s*t/num_splits, (s+1)*t/num_splits). core_begin/core_end record the
// partial-index -> core mapping bounds; the kernel derives the exact core as
// (partial_index % active_cores) and the merge core for task i as
// (i % combine_cores).
// ---------------------------------------------------------------------------
struct Mxfp8SplitDescriptor {
    uint32_t kv_begin;
    uint32_t kv_end;
    uint32_t core_begin;
    uint32_t core_end;
    uint32_t reserved[4];
};
static_assert(sizeof(Mxfp8SplitDescriptor) == 32, "Mxfp8SplitDescriptor must be 32B");
static_assert(std::is_trivially_copyable<Mxfp8SplitDescriptor>::value,
              "Mxfp8SplitDescriptor must be trivially copyable");

// ---------------------------------------------------------------------------
// Split/combine workspace descriptor (plan-side). The workspace holds THREE
// fp32 arrays indexed by PHYSICAL query row (row = q_starts[b] + q), head and
// split; each array is a 32B-aligned section of its own, sized from its own
// aligned end (e.g. B1/H1/splits=4 -> the two 16-byte
// stats each occupy a 32-byte section). Strides are fp32 elements:
//   row_max   [q_total_rows][Hq][splits]
//   row_sum   [q_total_rows][Hq][splits]
//   partial_o [q_total_rows][Hq][splits][Dv]
// section_size = AlignUp32(cells * element_bytes); workspace_bytes (live view)
// = the aligned end of partial_o. Element address:
//   stats: row*s0 + hq*s1 + s
//   O:     row*s0 + hq*s1 + s*s2 + d
// Per-row stable merge: m = max_s(m_s); sum = SUM_s sum_s*exp(m_s-m);
// O = SUM_s O_s*exp(m_s-m) / sum (numerator normalized by the denominator
// sum); lse = m + log(sum) (the denominator is accumulated before the FP8 cast). Empty split writes neutral
// partials (m=-inf, sum=0, O=0); all-empty row -> O=0, LSE=+inf at the final
// write-back (FA3 convention).
// ---------------------------------------------------------------------------
struct Mxfp8CombineDescriptor {
    uint64_t row_max_bytes; // section offset within the workspace
    uint64_t row_sum_bytes;
    uint64_t partial_o_bytes;
    uint64_t row_max_size; // section size in bytes, 32B aligned (live effSplits view)
    uint64_t row_sum_size;
    uint64_t partial_o_size;
    uint64_t workspace_bytes; // live view: aligned end of partial_o
    uint32_t row_max_s0;      // Hq * splits
    uint32_t row_max_s1;      // splits
    uint32_t partial_o_s0;    // Hq * splits * Dv
    uint32_t partial_o_s1;    // splits * Dv
    uint32_t partial_o_s2;    // Dv
    uint32_t reserved[1];
};
static_assert(sizeof(Mxfp8CombineDescriptor) == 80, "Mxfp8CombineDescriptor must be 80B");
static_assert(std::is_trivially_copyable<Mxfp8CombineDescriptor>::value,
              "Mxfp8CombineDescriptor must be trivially copyable");

// Static workspace upper bound (bytes). q_rows_static is the TRUE physical Q
// row bound the split partials must cover (TND: packed total rows; BSND:
// B*S — passed from the host, never read back from device); splits_static is
// the split count the workspace was sized for. The three
// sections are each aligned to their own 32B end. All multiplications are
// 64-bit (checked by the host against INT64_MAX before this call; the AICPU
// recomputes against workspace_capacity).
FA3_MX_CONSTEXPR uint64_t Mxfp8WorkspaceBytes(uint64_t q_rows_static, uint32_t heads_q, uint32_t head_dim_v,
                                              uint32_t splits_static)
{
    if (splits_static <= 1) {
        return 0;
    }
    const uint64_t cells = q_rows_static * heads_q * splits_static;
    return 2 * AlignUp64(cells * sizeof(float), kAlign) +
           AlignUp64(cells * static_cast<uint64_t>(head_dim_v) * sizeof(float), kAlign);
}

// ---------------------------------------------------------------------------
// Metadata plan header. Written by the AICPU (create and out= refresh); the
// kernel treats the plan as its only source of truth for length-derived data.
// Transactional refresh contract (Mxfp8MetadataArgs.op_kind):
//   - kOpRefresh + validation failure -> the AICPU writes NOTHING; every byte
//     of the prior valid plan INCLUDING the commit markers stays intact and
//     the old plan remains fully valid/consumable (captured graphs keep
//     replaying it).
//   - kOpCreate (or unknown op_kind) + validation failure -> the whole plan
//     region is ZERO-FILLED (deterministic invalid: magic=kMagicInvalid,
//     plan_valid=0; no uninitialized garbage).
//   - Validation success -> memset + full write; magic/abi_version/plan_valid
//     are written LAST so a partially aborted write is never observable as a
//     valid plan.
// The kernel checks magic/abi_version/plan_valid first and writes NO outputs
// when invalid.
// All array offsets are relative to the plan buffer start, 32B aligned.
// ---------------------------------------------------------------------------
struct Mxfp8MetadataHeader {
    uint32_t magic;       // kMagic
    uint32_t abi_version; // kAbiVersion
    uint32_t plan_valid;  // 1 after a successful AICPU validation+write
    uint32_t format_mode; // kModeMxfp8Fwd
    uint32_t layout;      // kLayoutTnd / kLayoutBsnd
    uint32_t packed;      // cu_seqlens_q present (TND)
    uint32_t paged;       // page_table present
    uint32_t causal;
    uint32_t is_local;
    uint32_t has_softcap; // setting at creation time; forward uses the call's softcap
    uint32_t num_splits;  // effective split count, domain [0, block_dim] (1 = no split)
    uint32_t batch;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t head_dim; // 128/192
    uint32_t head_dim_v;
    uint32_t page_size;      // 128 when paged, else 0
    uint32_t max_blocks;     // page-table width (0 dense)
    uint32_t total_pages;    // physical page capacity hint (UINT32_MAX unknown, 0 dense)
    uint32_t q_capacity;     // static Q capacity per sequence
    uint32_t kv_capacity;    // static KV capacity per sequence
    uint32_t q_total_rows;   // TRUE total Q row bound (TND: packed total; BSND: B*S);
                             // static, passed from the host via Mxfp8MetadataArgs
                             // (never read back from device)
    uint32_t q_block_rows;   // kQBlockRows
    uint32_t kv_block_rows;  // kKvBlockRows
    uint32_t total_q_blocks; // live Q-block count across the batch
    uint32_t max_q_blocks;   // static per-sequence bound ceil(q_capacity / q_block_rows)
    uint32_t total_tasks;    // grid size: no split -> total_q_blocks*Hq;
                             // split -> total_q_blocks*Hq*num_splits
    uint32_t block_dim;      // hardware AIC cores at plan time
    uint32_t active_cores;   // core bound for the plan's per-head task grid
    uint32_t combine_cores;  // merge tasks (0 = no split)
    int64_t window_left;
    int64_t window_right;
    uint64_t total_bytes;
    uint64_t workspace_bytes;   // static upper bound (Mxfp8WorkspaceBytes)
    uint64_t off_q_starts;      // int32[batch+1] q row bases (packed: cu_seqlens_q[b];
                                // BSND: b*S); partial row = q_starts[b] + q
    uint64_t off_q_lengths;     // int32[batch] live q lengths
    uint64_t off_kv_lengths;    // int32[batch] live kv lengths
    uint64_t off_qblock_prefix; // uint32[batch+1] cumulative Q-block counts
    uint64_t off_vscale_prefix; // uint32[batch+1] 64-chunk V-scale starts (dense packed)
    uint64_t off_kv_prefix;     // uint32[batch+1] cumulative physical KV tokens (dense packed)
    uint64_t off_splits;        // Mxfp8SplitDescriptor[split_capacity] (capacity-sized section;
                                // slots >= num_splits are zeroed, never consumed)
    uint64_t off_combine;       // Mxfp8CombineDescriptor (1)
    uint32_t split_capacity;
    uint32_t has_q_padding;
};
static_assert(std::is_trivially_copyable<Mxfp8MetadataHeader>::value, "Mxfp8MetadataHeader must be trivially copyable");

// One 32-byte descriptor per possible split. With a known batch the host can
// recover split capacity from the tensor size, including after a plain copy.
FA3_MX_CONSTEXPR uint64_t Mxfp8MetadataBytes(uint32_t batch, uint32_t split_capacity)
{
    const uint64_t header = AlignUp64(sizeof(Mxfp8MetadataHeader), kAlign);
    const uint64_t per_seq = AlignUp64(static_cast<uint64_t>(batch + 1) * 4, kAlign);
    const uint64_t per_batch = AlignUp64(static_cast<uint64_t>(batch) * 4, kAlign);
    const uint64_t split_sec = AlignUp64(sizeof(Mxfp8SplitDescriptor) * static_cast<uint64_t>(split_capacity), kAlign);
    const uint64_t combine_sec = AlignUp64(sizeof(Mxfp8CombineDescriptor), kAlign);
    // q_starts, qblock_prefix, vscale_prefix, kv_prefix (batch+1 each);
    // q_lengths, kv_lengths (batch each).
    const uint64_t arrays = 4 * per_seq + 2 * per_batch;
    return header + arrays + split_sec + combine_sec;
}

// Fixed section offsets (matches Mxfp8MetadataBytes arithmetic).
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetQStarts(uint32_t /*batch*/)
{
    return AlignUp64(sizeof(Mxfp8MetadataHeader), kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetQLengths(uint32_t batch)
{
    return Mxfp8OffsetQStarts(batch) + AlignUp64(static_cast<uint64_t>(batch + 1) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetKvLengths(uint32_t batch)
{
    return Mxfp8OffsetQLengths(batch) + AlignUp64(static_cast<uint64_t>(batch) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetQblockPrefix(uint32_t batch)
{
    return Mxfp8OffsetKvLengths(batch) + AlignUp64(static_cast<uint64_t>(batch) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetVscalePrefix(uint32_t batch)
{
    return Mxfp8OffsetQblockPrefix(batch) + AlignUp64(static_cast<uint64_t>(batch + 1) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetKvPrefix(uint32_t batch)
{
    return Mxfp8OffsetVscalePrefix(batch) + AlignUp64(static_cast<uint64_t>(batch + 1) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetSplits(uint32_t batch)
{
    return Mxfp8OffsetKvPrefix(batch) + AlignUp64(static_cast<uint64_t>(batch + 1) * 4, kAlign);
}
FA3_MX_CONSTEXPR uint64_t Mxfp8OffsetCombine(uint32_t batch, uint32_t split_capacity)
{
    return Mxfp8OffsetSplits(batch) +
           AlignUp64(sizeof(Mxfp8SplitDescriptor) * static_cast<uint64_t>(split_capacity), kAlign);
}

// Optional suffix following the complete v4 plan. Each core reads one
// aligned descriptor. Even a one-split extended plan is bigger than every
// legacy split capacity for the same batch and device.
struct Mxfp8FiaCoreRange {
    uint32_t begin;
    uint32_t end;
    uint32_t candidateEnd; // AICPU scratch while comparing partitions
    uint32_t reserved[5];
};
static_assert(sizeof(Mxfp8FiaCoreRange) == sizeof(Mxfp8SplitDescriptor));

FA3_MX_CONSTEXPR uint64_t Mxfp8FiaPlanExtra(uint32_t cores)
{
    return static_cast<uint64_t>(cores) * sizeof(Mxfp8FiaCoreRange);
}

// ---------------------------------------------------------------------------
// Per-call forward launch args (host -> AI Core kernel). POD by value.
// All pointers are uint64 device addresses (raw data_ptr of each logical
// tensor; data_ptr already includes storage_offset, so strides below are
// measured from these pointers). Strides are in elements.
// ---------------------------------------------------------------------------
struct Mxfp8FwdLaunchArgs {
    // Device pointers (0 = absent).
    uint64_t q;       // E4M3FN
    uint64_t k;       // E4M3FN cache
    uint64_t v;       // E4M3FN cache
    uint64_t q_scale; // E8M0 as uint8
    uint64_t k_scale;
    uint64_t v_scale;
    uint64_t out;        // BF16
    uint64_t lse;        // FP32, 0 when return_lse == 0
    uint64_t page_table; // int32 [batch, max_blocks], 0 when dense
    uint64_t metadata;   // plan buffer (created or consumed; never absent)
    uint64_t workspace;  // split partials workspace (0 when static size is 0)

    // Strides in elements (unused higher strides are 0).
    int64_t q_s0, q_s1, q_s2, q_s3; // TND rank 3: s3 = 0
    int64_t k_s0, k_s1, k_s2, k_s3;
    int64_t v_s0, v_s1, v_s2, v_s3;
    int64_t qscale_s0, qscale_s1, qscale_s2, qscale_s3, qscale_s4;
    int64_t kscale_s0, kscale_s1, kscale_s2, kscale_s3, kscale_s4;
    int64_t vscale_s0, vscale_s1, vscale_s2, vscale_s3, vscale_s4;
    int64_t page_table_s0, page_table_s1;

    // Geometry (all static; the kernel must re-check against the plan).
    uint32_t batch;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t head_dim;
    uint32_t head_dim_v;
    uint32_t page_size;     // 0 dense
    uint32_t max_blocks;    // 0 dense
    uint32_t q_rows;        // packed: total Q tokens; BSND: seqlen per batch
    uint32_t q_total_rows;  // physical Q rows: TND = packed total, BSND = B*S
    uint32_t q_capacity;    // static per-sequence Q bound
    uint32_t kv_capacity;   // static per-sequence KV bound
    uint32_t k_blocks;      // physical pages P when paged, else 0
    uint32_t vscale_chunks; // dense V-scale chunk extent for bound checks; paged: 0
    uint32_t layout;        // kLayoutTnd / kLayoutBsnd
    uint32_t mode;          // kModeMxfp8Fwd
    uint32_t num_splits;    // requested 0..block_dim (effective lives in the plan)
    uint32_t return_lse;
    int64_t window_left;
    int64_t window_right;
    uint32_t causal;
    uint32_t is_local;
    uint32_t has_softcap;
    float softmax_scale;
    float softcap;
    uint32_t block_dim;    // device AIC cores
    uint32_t launch_cores; // cores this launch actually uses (static upper bound)
    uint32_t split_capacity;
    uint32_t has_fia_ranges; // sized optional suffix on the supplied metadata
    uint32_t fia_kv_layout;  // 0 continuous, 1 token-major page, 2 head-major page
    uint32_t reserved[4];
};
static_assert(sizeof(Mxfp8FwdLaunchArgs) == 464);
static_assert(std::is_trivially_copyable<Mxfp8FwdLaunchArgs>::value, "Mxfp8FwdLaunchArgs must be trivially copyable");

// ---------------------------------------------------------------------------
// AICPU plan args (host -> ComputeMxfp8Metadata, copied to the device CPU).
// The AICPU reads the live length tensors on NPU, VALIDATES them (negative
// lengths, non-monotonic packed prefixes, capacities, length-tensor strides,
// metadata/workspace capacities) and writes the complete plan (header +
// arrays) into meta_out. Used for both create and out= refresh; the
// rejection behavior is transactional and depends on op_kind (see above):
// refresh -> no writes at all (prior plan stays valid), create -> zero-fill.
// ---------------------------------------------------------------------------
struct Mxfp8MetadataArgs {
    uint64_t cu_seqlens_q;  // int32[batch+1], 0 for BSND
    uint64_t cache_seqlens; // int32[batch]
    uint64_t meta_out;      // plan buffer (meta_capacity bytes)
    int64_t cu_seqlens_q_stride;
    int64_t cache_seqlens_stride;
    uint32_t batch;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t head_dim;
    uint32_t head_dim_v;
    uint32_t page_size; // 0 dense
    uint32_t max_blocks;
    uint32_t total_pages; // physical page capacity hint (UINT32_MAX unknown, 0 dense)
    uint32_t q_capacity;
    uint32_t kv_capacity;
    uint32_t q_total_rows; // physical Q rows: TND = packed total, BSND = B*S
    uint32_t q_rows;       // BSND: per-batch seqlen S (TND: 0)
    uint32_t packed;
    uint32_t causal;
    uint32_t is_local;
    uint32_t has_softcap;
    int64_t window_left;
    int64_t window_right;
    uint32_t num_splits;       // requested 0..block_dim
    uint32_t workspace_splits; // static split count the workspace was sized for
    uint32_t block_dim;        // hardware AIC cores
    uint32_t layout;
    uint64_t meta_capacity;      // bytes in meta_out
    uint64_t workspace_capacity; // bytes in the split workspace
    // Operation kind (revision-2 transactional refresh contract; reuses the
    // former reserved[0] slot — NO displacement, same struct size):
    //   kOpCreate  (0, zero-init default): create a fresh plan. A rejected
    //              create ZERO-FILLS the whole plan region (deterministic
    //              invalid: magic=kMagicInvalid, plan_valid=0 — never leaves
    //              uninitialized garbage that could look valid).
    //   kOpRefresh (1): out= in-place refresh. A rejected refresh writes
    //              NOTHING — every byte of the prior valid plan, markers
    //              included, stays intact and remains fully consumable by
    //              the kernel (captured-graph replay keeps working).
    // Any other value is treated as create (deterministic invalid on reject).
    // The host sets this at every AICPU launch (host.cpp); it is NOT inferred
    // from device memory (no D2H, no uninitialized-storage reads).
    uint32_t op_kind;
    uint64_t cu_seqlens_k; // optional packed physical KV offsets
    int64_t cu_seqlens_k_stride;
    uint64_t seqused_q; // optional live query lengths within the physical Q spans
    int64_t seqused_q_stride;
};
static_assert(std::is_trivially_copyable<Mxfp8MetadataArgs>::value, "Mxfp8MetadataArgs must be trivially copyable");

// ---------------------------------------------------------------------------
// Cross-TU entry points.
// ---------------------------------------------------------------------------

// The launch stubs live in kernel.cpp.
void mxfp8_launch_metadata(aclrtStream stream, Mxfp8MetadataArgs& args);

bool mxfp8_has_fusion_layout();
void mxfp8_launch_forward(aclrtStream stream, uint32_t cores, const Mxfp8FwdLaunchArgs& args, bool pairedQueryHeads);
void mxfp8_launch_merge(aclrtStream stream, const Mxfp8FwdLaunchArgs& args);

#undef FA3_MX_CONSTEXPR
} // namespace fa_mxfp8

// The AICPU entry is built in fa_metadata.aicpu with the other FA3 planners.
#ifndef FLASH_ATTN_MXFP8_HOST_ONLY
extern __global__ __aicpu__ uint32_t ComputeMxfp8Metadata(void* args);
#endif

#endif // FLASH_ATTN_MXFP8_950_CSRC_ABI_H
