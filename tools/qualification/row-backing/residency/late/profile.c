/* SPDX-License-Identifier: MIT */
/* Inspect the host selector from the linked archive without running the model. */
#include "lie/qwen_moe_vector.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned flags(lie_qwen_q4_prefill_plan p) {
    return p.defer_residual | (p.wide_down << 1) | (p.mixed_tiles << 2) |
           (p.wide_pair << 3) | (p.fused_gdn << 4);
}

int main(void) {
    const lie_qwen_q4_prefill_overrides overrides = {
        getenv("LIE_QWEN_Q4_DEFER_RESIDUAL"), getenv("LIE_QWEN_Q4_MXFP4_WIDE_DOWN"),
        getenv("LIE_QWEN_Q4_WIDE_MIXED_TILES"), getenv("LIE_QWEN_Q4_WIDE_PAIR"),
        getenv("LIE_QWEN_GDN_PREFILL_FUSED")
    };
    for (unsigned i = 0; i < 10; ++i) {
        const unsigned start = 2048*i;
        const bool qualified = lie_qwen_q4_prefill_qualified_chunk(start, 2048, 262273);
        const unsigned automatic = flags(lie_qwen_q4_prefill_plan_resolve(qualified, NULL));
        const unsigned explicit_plan = flags(lie_qwen_q4_prefill_plan_resolve(qualified, &overrides));
        assert(automatic == (i < 4 ? 31u : 0u));
        assert(explicit_plan == 31u);
        printf("%u %u %u\n", start + 2048, automatic, explicit_plan);
    }
}
