/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_TOKEN_OPS_H
#define LIE_QWEN_TOKEN_OPS_H
#include "lie/qwen_launch.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Geometry of the original kernels only. No CPU inference or precision policy. */
typedef enum {
    LIE_QWEN_TOKEN_EMBED,
    LIE_QWEN_TOKEN_RMS,
    LIE_QWEN_TOKEN_ROUTER,
    LIE_QWEN_TOKEN_EXPERT_COUNTS,
    LIE_QWEN_TOKEN_MOE_SCALAR,
    LIE_QWEN_TOKEN_MOE_VEC4,
    LIE_QWEN_TOKEN_MOE_HALF,
    LIE_QWEN_TOKEN_MTP_HIDDEN,
    LIE_QWEN_TOKEN_MTP_EMBED,
    LIE_QWEN_TOKEN_MTP_HIDDEN_VEC4,
    LIE_QWEN_TOKEN_MTP_EMBED_VEC4
} lie_qwen_token_operation;
typedef struct {
    uint32_t rows, width, groups, streams, experts, used, stride, storage_type;
} lie_qwen_token_shape;
typedef struct {
    lie_qwen_token_operation operation;
    lie_qwen_launch_grid grid;
    uint32_t group_dim, max_experts;
    size_t slots, count_bytes;
} lie_qwen_token_plan;
bool lie_qwen_token_plan_make(lie_qwen_token_operation, const lie_qwen_token_shape *,
                              lie_qwen_token_plan *);
/* Diagnostic exact-verifier grouping; original per-row top-k arithmetic. */
bool lie_qwen_router_topk_rows_candidate(const lie_qwen_token_shape *, uint32_t max_rows,
                                         bool prefill);
/* Original scalar/vec4 injection partition arithmetic, overflow-safe. */
uint32_t lie_qwen_hc_inject_parts(uint32_t hidden, bool vec4);
#ifdef __cplusplus
}
#endif
#endif
