/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_SSM_PROJECT_CONV_H
#define LIE_HIP_QWEN_SSM_PROJECT_CONV_H

#include "lie/qwen_recurrent.h"
#include "lie/qwen_vector.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The deep setting is an explicit opt-in for original-model qualification. */
uint32_t lie_qwen_ssm_project_conv_context_limit(const char *setting);
bool lie_qwen_ssm_project_conv_context_enabled(uint32_t limit, bool automatic,
    uint32_t position, uint32_t capacity);
bool lie_qwen_ssm_project_conv_model_default(uint32_t position, uint32_t capacity,
    uint32_t gate_type, uint32_t up_type, uint32_t down_type);

typedef struct {
    const void *weights, *input;
    float *output;
    size_t weight_bytes, input_bytes, output_bytes;
} lie_qwen_ssm_project_conv_input;

typedef struct {
    lie_qwen_ssm_project_conv_input projection;
    const float *taps;
    float *history;
    float *convolved;
} lie_qwen_ssm_project_conv_binding;

/* Geometry and phase are locked to the original Antirez singleton AR route.
 * The launch borrows disjoint spans through stream completion. */
bool lie_qwen_ssm_project_conv_select(const lie_qwen_dense_request *, bool ordinary,
    bool matrix_rows, bool speculative, bool projections_ready, bool packed_ssm,
    uint32_t key_heads, uint32_t value_heads, uint32_t dimension, uint32_t taps);
bool lie_qwen_ssm_project_conv_bind(const lie_qwen_ssm_project_conv_binding *,
    const lie_qwen_dense_request *, lie_qwen_vector_plan *);
bool lie_hip_qwen_ssm_project_conv_c1(const lie_qwen_ssm_project_conv_binding *,
    const lie_qwen_dense_request *, void *stream);
bool lie_hip_qwen_gdn_projected_c1(const lie_qwen_gdn_bindings *, void *stream);

#ifdef __cplusplus
}
#endif
#endif
