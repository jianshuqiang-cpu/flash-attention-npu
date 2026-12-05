/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#ifndef ASCEND910_CAUSAL_MASK_HPP
#define ASCEND910_CAUSAL_MASK_HPP

#include "kernel_operator.h"

namespace fa_forward {

// Scores are laid out head-major within each subblock. Only the boundary
// columns need per-row masks. The common masked suffix uses vector repeats.
__aicore__ inline void ApplyCausalMask(const AscendC::LocalTensor<float>& sTile, uint32_t rowNumCurLoop,
                                      uint32_t columnNum, uint32_t columnNumRound, int64_t diagS0,
                                      uint32_t rowOffset, uint32_t qSBlockSize)
{
    AscendC::SetMaskNorm();
    uint32_t token = rowOffset % qSBlockSize;
    uint32_t r = 0;
    while (r < rowNumCurLoop) {
        const uint32_t segLen = AscendC::Std::min(rowNumCurLoop - r, qSBlockSize - token);
        const int64_t v0 = diagS0 + static_cast<int64_t>(token) + 1;
        const int64_t vLast = v0 + static_cast<int64_t>(segLen) - 1;
        const int32_t maxV = vLast <= 0
                                 ? 0
                                 : (vLast >= static_cast<int64_t>(columnNum) ? static_cast<int32_t>(columnNum)
                                                                             : static_cast<int32_t>(vLast));
        const uint32_t rectStart = AscendC::Std::min(static_cast<uint32_t>((maxV + 7) & ~7), columnNumRound);
        for (uint32_t c = rectStart; c < columnNumRound; c += 64U) {
            const uint32_t lanes = AscendC::Std::min(64U, columnNumRound - c);
            uint64_t bits[2] = {(lanes >= 64U ? ~uint64_t{0} : ((uint64_t{1} << lanes) - uint64_t{1})),
                                uint64_t{0}};
            AscendC::Duplicate<float, true>(sTile[r * columnNumRound + c], -3.0e38f, bits,
                                            static_cast<uint8_t>(segLen), 1,
                                            static_cast<uint8_t>(columnNumRound / 8));
        }
        if (rectStart != 0U) {
            for (uint32_t i = 0; i < segLen; ++i) {
                const int64_t rowVisible = v0 + static_cast<int64_t>(i);
                const int32_t visible = rowVisible <= 0 ? 0
                                                        : (rowVisible >= static_cast<int64_t>(columnNum)
                                                               ? static_cast<int32_t>(columnNum)
                                                               : static_cast<int32_t>(rowVisible));
                const uint32_t start = static_cast<uint32_t>(visible);
                if (start < rectStart) {
                    const uint32_t pos = start & ~7U;
                    const uint32_t shift = start - pos;
                    const uint32_t lanes = AscendC::Std::min(rectStart - start, 64U - shift);
                    uint64_t bits[2] = {(lanes >= 64U ? ~uint64_t{0} : ((uint64_t{1} << lanes) - uint64_t{1}))
                                            << shift,
                                        uint64_t{0}};
                    AscendC::Duplicate<float, true>(sTile[(r + i) * columnNumRound + pos], -3.0e38f, bits, 1, 1, 8);
                    if (rectStart > pos + 64U) {
                        uint64_t tail[2] = {0xFFULL, uint64_t{0}};
                        AscendC::Duplicate<float, true>(sTile[(r + i) * columnNumRound + pos + 64U], -3.0e38f, tail,
                                                        1, 1, 8);
                    }
                }
            }
        }
        token = 0;
        r += segLen;
    }
    AscendC::SetVectorMask<int8_t>(~uint64_t{0}, ~uint64_t{0});
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace fa_forward

#endif
