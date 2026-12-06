// Copyright (c) 2026, Minghua Shen.
//
// Whole-query-row partitioning for arch35 D128 prefill. The FIA no-FlashDecode
// scheduler walks (batch, Q head, Q tile) and never splits a row between cores.
// Populate the ranges when the AICPU validates the live lengths.
#pragma once

#include <algorithm>
#include <cstdint>
#include "abi.h"

namespace fa_mxfp8 {
namespace prefill_schedule {

struct Row {
    uint32_t blocks;
    uint32_t lastCost;
    uint64_t cost;
};

inline Row Measure(uint32_t q, uint32_t k, uint32_t tile, bool causal)
{
    const uint32_t m = std::min(128U, q - tile * 128);
    const uint32_t visible = causal ? k - q + tile * 128 + m : k;
    const uint32_t blocks = (visible + 511) / 512;
    const uint32_t mCost = 6 * ((m + 15) / 16);
    const uint32_t lastWidth = std::min(512U, k - (blocks - 1) * 512);
    const uint32_t lastCost = mCost + 10 * ((lastWidth + 63) / 64);
    return {blocks, lastCost, static_cast<uint64_t>(blocks - 1) * (mCost + 80) + lastCost};
}

inline void MakeRanges(const Mxfp8MetadataArgs& a, const int32_t* qLengths, const int32_t* kvLengths,
                       uint32_t totalTasks, Mxfp8FiaCoreRange* ranges)
{
    uint64_t totalBlocks = 0, totalCost = 0, largestRow = 0;
    for (uint32_t b = 0; b < a.batch; ++b) {
        const uint32_t q = qLengths[b], k = kvLengths[b];
        if (q && (!k || (a.causal && k < q))) {
            return; // Empty/masked rows use FA3's existing numerical convention.
        }
        const uint32_t tiles = (q + 127) / 128;
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const Row row = Measure(q, k, tile, a.causal);
            totalBlocks += static_cast<uint64_t>(row.blocks) * a.num_heads_q;
            totalCost += row.cost * a.num_heads_q;
            largestRow = std::max(largestRow, row.cost);
        }
    }
    const uint32_t maxCores = std::min(a.block_dim, totalTasks);
    if (!maxCores) {
        return;
    }
    // FIA searches from floor((1 + sqrt(1 + 4 * totalBlocks)) / 2).
    uint32_t minCores = 1;
    while (minCores < maxCores && static_cast<uint64_t>(minCores) * (minCores + 1U) <= totalBlocks) {
        ++minCores;
    }
    uint64_t best = UINT64_MAX;
    for (uint32_t n = minCores; n <= maxCores; ++n) {
        uint64_t remaining = totalCost, worst = 0;
        uint32_t task = 0, b = 0, head = 0, tile = 0;
        for (uint32_t core = 0; core < n; ++core) {
            const uint64_t target = std::max(largestRow, remaining / (n - core));
            uint64_t load = 0;
            while (task < totalTasks) {
                while (qLengths[b] == 0) {
                    ++b;
                }
                const uint32_t q = qLengths[b];
                const Row row = Measure(q, kvLengths[b], tile, a.causal);
                // FIA allows half of the last 512-token block as rounding slack.
                if (load + row.cost > target + row.lastCost / 2) {
                    break;
                }
                load += row.cost;
                ++task;
                if (++tile == (q + 127) / 128) {
                    tile = 0;
                    if (++head == a.num_heads_q) {
                        head = 0;
                        ++b;
                    }
                }
            }
            ranges[core].candidateEnd = task;
            remaining -= load;
            worst = std::max(worst, load);
        }
        if (!remaining && worst < best) {
            best = worst;
            uint32_t begin = 0;
            for (uint32_t core = 0; core < a.block_dim; ++core) {
                const uint32_t end = core < n ? ranges[core].candidateEnd : totalTasks;
                ranges[core].begin = begin;
                ranges[core].end = end;
                begin = end;
            }
        }
    }
    for (uint32_t core = 0; core < a.block_dim; ++core) {
        ranges[core].candidateEnd = 0;
    }
}
} // namespace prefill_schedule
} // namespace fa_mxfp8
