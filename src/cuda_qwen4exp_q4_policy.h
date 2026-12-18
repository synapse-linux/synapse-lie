/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q4_POLICY_H
#define LIE_CUDA_QWEN4EXP_Q4_POLICY_H

#include "lie/kernel_plan.h"
#include <stdlib.h>

#ifndef LIE_SPARK_Q4_GROUPED_PREFILL
#define LIE_SPARK_Q4_GROUPED_PREFILL 0
#endif

/* The planner and the prefix identity must resolve the same Q4 policy. */
static inline bool lie_qwen4exp_q4_grouped_prefill(void) {
    return lie_kernel_variant_enabled(LIE_SPARK_Q4_GROUPED_PREFILL,
        getenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL"));
}
static inline bool lie_qwen4exp_moe_q4_grouped_rows(uint32_t rows) {
    return rows == 2048u ||
        (rows >= 1024u && rows < 2048u && lie_kernel_variant_enabled(true,
            getenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL")));
}
static inline bool lie_qwen4exp_q4_shared_q8_prefill(bool grouped) {
    return lie_kernel_variant_enabled(grouped, getenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL"));
}
static inline bool lie_qwen4exp_q4_down_mma(void) {
    return lie_kernel_variant_enabled(false, getenv("LIE_DIAG_SPARK_Q4_DOWN_MMA"));
}
#endif
