/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_H
#define LIE_QWEN_HC_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
 LIE_QWEN_HC_MIX_SCALAR,LIE_QWEN_HC_MIX_VEC4,LIE_QWEN_HC_MIX_F16,
 LIE_QWEN_HC_COMBINE_F32,LIE_QWEN_HC_COMBINE_F16,LIE_QWEN_HC_COMBINE_F32_HALF,
 LIE_QWEN_HC_MOE_F32,LIE_QWEN_HC_MOE_F32_HALF,LIE_QWEN_HC_MOE_F16,
 LIE_QWEN_HC_DEFERRED_F32,LIE_QWEN_HC_DEFERRED_HALF,LIE_QWEN_HC_RECONSTRUCT,
 LIE_QWEN_HC_MIX_DEFERRED,
 LIE_QWEN_HC_COMBINE_F32_VEC4,LIE_QWEN_HC_COMBINE_F16_VEC4,LIE_QWEN_HC_MIX_F16_FALLBACK
} lie_qwen_hc_operation;
typedef struct {
 uint32_t rows,hidden,streams,inject_parts,used,gate_stride,rank;
 bool decode;
} lie_qwen_hc_shape;
typedef struct {
 lie_qwen_hc_operation route;
 uint32_t grid_x,grid_y,threads,inject_parts;
 uint32_t inject_grid_x,inject_grid_y,inject_threads;
 size_t elements;
} lie_qwen_hc_plan;
/* Selected HC host admission only. Tensor types are GGUF storage IDs;
 * numerical calls, stage publication and fallback remain with the caller. */
typedef struct {
 uint32_t storage_type,rows,cols;
} lie_qwen_hc_binding;
typedef struct {
 uint32_t rows,max_batch,max_half_cols,hidden,streams,rank,hc_dim;
 lie_qwen_hc_binding down,up,inject;
 bool xn_half,matrix_rows,inject_output,has_inject;
} lie_qwen_hc_projection_request;
typedef struct {
 bool extras,fused_projection,fused_raw_projection,fused_scalar_projection;
} lie_qwen_hc_projection_route;
bool lie_qwen_hc_projection_route_make(const lie_qwen_hc_projection_request *,
                                      lie_qwen_hc_projection_route *);
/* Existing geometry/eligibility only. No allocation, device access, scheduling
 * or precision change. Invalid/index-overflow leaves output unchanged. */
bool lie_qwen_hc_plan_make(lie_qwen_hc_operation,const lie_qwen_hc_shape *,lie_qwen_hc_plan *);
#ifdef __cplusplus
}
#endif
#endif
