/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MOE_VECTOR_H
#define LIE_QWEN_MOE_VECTOR_H
#include "lie/gpu_launch.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Original grouped descriptor: eight independent token rows per expert. */
typedef struct {
    int32_t expert, anchor, token[8];
    uint32_t slots[8];
} lie_qwen_moe_batch_group;
typedef struct {
    uint32_t storage_type, k, m, tokens, used, input_stride;
    bool gated, fixed_q2_down;
} lie_qwen_moe_vector_shape;
typedef enum {
    LIE_QWEN_MOE_VECTOR,
    LIE_QWEN_MOE_GROUP_SLOTS,
    LIE_QWEN_MOE_GROUP_BATCH,
    LIE_QWEN_MOE_GROUPED,
    LIE_QWEN_MOE_GROUPED_SINGLE,
    LIE_QWEN_MOE_BATCH_WAVE64,
    LIE_QWEN_MOE_BATCH_SINGLE_WAVE64,
    LIE_QWEN_MOE_FIXED_Q2_DOWN
} lie_qwen_moe_vector_operation;
typedef struct {
    lie_qwen_moe_vector_operation operation;
    lie_gpu_launch_grid grid;
    uint32_t block_x, block_y;
} lie_qwen_moe_vector_step;
typedef struct {
    lie_qwen_moe_vector_step steps[3];
    uint32_t count, row_group, row_stride, output_stride, expert_stride;
    size_t group_bytes;
    bool wave64;
} lie_qwen_moe_vector_plan;
/* Host metadata only; original formats, grouped/split and wave selection.
 * Device IDs and borrowed buffer extents remain the admitted caller contract.
 * Refusal leaves plan unchanged; there is no allocation or GPU readback. */
bool lie_qwen_moe_vector_plan_make(const lie_qwen_moe_vector_shape *, lie_qwen_moe_vector_plan *);
bool lie_qwen_moe_batch_wave64_plan_make(uint32_t k, uint32_t rows, uint32_t used,
                                         uint32_t input_stride, lie_qwen_moe_vector_plan *);
typedef struct {
    size_t q8_bytes, group_bytes, total_bytes;
    uint32_t padded_k;
} lie_qwen_moe_scratch_plan;
bool lie_qwen_moe_scratch_plan_make(uint32_t storage, uint32_t k, uint32_t input_k, uint32_t tokens,
                                    uint32_t experts, uint32_t used, bool gated,
                                    lie_qwen_moe_scratch_plan *);
#ifdef __cplusplus
}
#endif
#endif
