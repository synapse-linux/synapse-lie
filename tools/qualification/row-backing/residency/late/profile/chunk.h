/* SPDX-License-Identifier: MIT */
#ifndef G01_Q4_PROFILE_CHUNK_H
#define G01_Q4_PROFILE_CHUNK_H

#include "lie/qwen_moe_vector.h"

/* Private experiment. The surrounding host checks still own model identity,
 * ordinary C1 text, full trunk, consumer layout and observer exclusions. */
static inline bool g01_q4_profile_chunk(uint32_t start, uint32_t count,
                                        uint32_t capacity, bool extended) {
    if (lie_qwen_q4_prefill_qualified_chunk(start, count, capacity))
        return true;
    return extended && capacity == 262273 && start >= 8192 &&
           lie_qwen_moe_q4_mixed_gate_prefix(start, count, capacity, true, 20480);
}

static inline unsigned g01_profile_mask(lie_qwen_q4_prefill_plan p) {
    return p.defer_residual | (p.wide_down << 1) | (p.mixed_tiles << 2) |
           (p.wide_pair << 3) | (p.fused_gdn << 4);
}

#endif
