/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VECTOR_H
#define LIE_QWEN_VECTOR_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Original Q8_1 activation blocks: F16 scale/sum plus32 signed codes.
 * This is distinct from Q8_0 weights and the tiled WMMA activation format. */
enum { LIE_QWEN_Q8_1_BLOCK_BYTES=36,LIE_QWEN_Q8_1_ROW_PADDING=512 };
typedef struct {
    uint64_t columns,padded_columns,stride_row,stride_plane,stride_group;
    uint32_t rows,planes,groups;
} lie_qwen_q8_1_view;
typedef struct {
    lie_qwen_q8_1_view view;
    size_t bytes;
    uint32_t grid_x,grid_y,grid_z,threads,fastdiv[3];
} lie_qwen_q8_1_plan;
bool lie_qwen_q8_1_plan_make(const lie_qwen_q8_1_view *,lie_qwen_q8_1_plan *);
bool lie_qwen_q8_1_contiguous(size_t rows,size_t columns,lie_qwen_q8_1_plan *);
typedef enum {LIE_QWEN_VECTOR_SINGLE,LIE_QWEN_VECTOR_BATCH,
    LIE_QWEN_VECTOR_MATRIX,LIE_QWEN_VECTOR_HC,LIE_QWEN_VECTOR_HC_GROUPED} lie_qwen_vector_route;
typedef struct {
    lie_qwen_vector_route route;
    uint32_t specialization,grid_x,grid_y,threads,input_stride;
    bool ragged,gated;
} lie_qwen_vector_plan;
/* Pure existing eligibility/launch policy. Invalid/overflow leaves output
 * unchanged; no allocation, quantization, scheduling or GPU synchronization. */
bool lie_qwen_vector_plan_make(size_t rows,size_t m,size_t k,bool gated,lie_qwen_vector_plan *);
#ifdef __cplusplus
}
#endif
#endif
