/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_F16_PROJECTION_H
#define LIE_QWEN_F16_PROJECTION_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_QWEN_F16_DENSE_Q8,LIE_QWEN_F16_DENSE_HALF,LIE_QWEN_F16_ATTENTION,
    LIE_QWEN_F16_HC_MIX_Q8,LIE_QWEN_F16_HC_MIX_RAW,LIE_QWEN_F16_HC_MIX_RAW_Q8,
    LIE_QWEN_F16_SSM
} lie_qwen_f16_projection_kind;
typedef enum {
    LIE_QWEN_F16_SHORT,LIE_QWEN_F16_NARROW,LIE_QWEN_F16_WIDE,
    LIE_QWEN_F16_HC_UP,LIE_QWEN_F16_EIGHT_ROWS,
    LIE_QWEN_F16_HALF,LIE_QWEN_F16_HALF_HC_DOWN,LIE_QWEN_F16_HALF_HC_UP,
    LIE_QWEN_F16_STACKED_QKV,LIE_QWEN_F16_MIX_Q8,LIE_QWEN_F16_MIX_RAW,
    LIE_QWEN_F16_MIX_RAW_Q8,LIE_QWEN_F16_CONV
} lie_qwen_f16_projection_route;
typedef struct {
    lie_qwen_f16_projection_route route;
    uint32_t grid_x,grid_y,threads,inject_parts,inject_threads,boundary_grid_x,boundary_grid_y;
} lie_qwen_f16_projection_plan;
/* Pure selected-profile geometry. Invalid/overflowing inputs leave out intact.
 * Q8 means original Q8_0 weights, not the F16 activation/output storage. */
bool lie_qwen_f16_projection_plan_make(lie_qwen_f16_projection_kind,
    size_t rows,size_t m,size_t k,lie_qwen_f16_projection_plan *out);
#ifdef __cplusplus
}
#endif
#endif
