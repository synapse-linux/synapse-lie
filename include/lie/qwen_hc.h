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
 LIE_QWEN_HC_COMBINE_F32_VEC4,LIE_QWEN_HC_COMBINE_F16_VEC4,LIE_QWEN_HC_MIX_F16_FALLBACK,
 /* Diagnostic: exact ordinary HC scale reduction owned by four lanes/wave. */
 LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE,
 /* Qualified gfx1151 caller: wave scale only for full 2048-row prefill. */
 LIE_QWEN_HC_COMBINE_F32_HALF_AUTO,
 /* Diagnostic: exact materialized norm plus next three injection parts. */
 LIE_QWEN_HC_COMBINE_NEXT_INJECT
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
 bool exact_verify_pair; /* 2..8-row verifier keeps scalar-row HC rounding */
} lie_qwen_hc_projection_request;
typedef struct {
 bool extras,fused_projection,fused_raw_projection,fused_scalar_projection;
} lie_qwen_hc_projection_route;
bool lie_qwen_hc_projection_route_make(const lie_qwen_hc_projection_request *,
                                      lie_qwen_hc_projection_route *);
/* Internal short-verifier candidate. Same scalar-row reduction trees, shared
 * F16 weight reads across two through eight F32 rows. No precision or state change.
 * Refusal leaves the output untouched; the retained scalar caller is fallback. */
typedef struct {
 uint32_t rows,down_grid,down_threads,up_grid,up_threads,inject_parts;
} lie_qwen_hc_pair_plan;
bool lie_qwen_hc_pair_plan_make(const lie_qwen_hc_projection_request *,
                               lie_qwen_hc_pair_plan *);
/* Host-only epilogue choice. The caller retains numerical launches, borrowed
 * buffer lifetime, error order and stage publication. Batch keeps its scalar
 * per-request arithmetic even when its concatenated row count is large. */
typedef enum {
 LIE_QWEN_HC_EPILOGUE_SCALAR_UP,
 LIE_QWEN_HC_EPILOGUE_HALF_FUSED,
 LIE_QWEN_HC_EPILOGUE_HALF,
 LIE_QWEN_HC_EPILOGUE_DEFERRED,
 LIE_QWEN_HC_EPILOGUE_RAW_Q8,
 LIE_QWEN_HC_EPILOGUE_RAW_F16,
 LIE_QWEN_HC_EPILOGUE_VEC4,
 LIE_QWEN_HC_EPILOGUE_SCALAR
} lie_qwen_hc_epilogue_kind;
typedef struct {
 uint32_t hidden,streams,inject_storage_type;
 bool inject_output,has_inject,xn_half,matrix_rows,normed,produce_q8;
 bool has_deferred,fused_projection,fused_raw_projection,fused_scalar_projection;
 bool batch;
} lie_qwen_hc_epilogue_request;
typedef struct {
 lie_qwen_hc_epilogue_kind kind;
 bool consume_deferred,fused_inject,vectorized,needs_inject_projection;
 bool refresh_f32_for_inject;
 uint32_t inject_parts;
} lie_qwen_hc_epilogue_route;
bool lie_qwen_hc_epilogue_route_make(const lie_qwen_hc_epilogue_request *,
                                   lie_qwen_hc_epilogue_route *);
/* Internal fixed-shape HC-down candidate: F16 weights/F32 activations,
 * eight rows, original wave32 reduction. No precision/storage change.
 * Only aligned pointers are admitted; failure leaves the plan untouched. */
typedef struct { uint32_t grid_x, threads; } lie_qwen_hc_down8_plan;
bool lie_qwen_hc_down8_plan_make(uint32_t storage_type, uint32_t rows,
    uint32_t output_width, uint32_t input_width, uintptr_t weights,
    uintptr_t input, lie_qwen_hc_down8_plan *);
/* Internal gfx1151 cache-projection candidate. Full groups use the existing
 * eight-row arithmetic; trailing rows retain the generic numerical path.
 * No dtype conversion, allocation or change to cache history. */
typedef struct {
 uint32_t grid_x, groups, threads, consumed_rows, tail_rows;
} lie_qwen_hc_cache_rows_plan;
bool lie_qwen_hc_cache_rows_plan_make(uint32_t storage_type, uint32_t rows,
    uint32_t output_width, uint32_t input_width, uintptr_t weights,
    uintptr_t input, lie_qwen_hc_cache_rows_plan *);
/* Existing geometry/eligibility only. No allocation, device access, scheduling
 * or precision change. Invalid/index-overflow leaves output unchanged. */
bool lie_qwen_hc_plan_make(lie_qwen_hc_operation,const lie_qwen_hc_shape *,lie_qwen_hc_plan *);
/* Diagnostic prefill-only original F16 HC-down/SiLU/narrow chain. Borrowed,
 * nonoverlapping spans; final activated F32 is still published. No allocation
 * or default selection. Refusal leaves the output plan unchanged. */
typedef struct {
 const void *weights,*input;
 float *activated;
 void *half;
 size_t weight_bytes,input_bytes,activated_bytes,half_bytes;
 uint32_t rows,m,k,streams;
} lie_qwen_hc_down_chain_bindings;
typedef struct { uint32_t grid_x,grid_y,threads; float scale; }
 lie_qwen_hc_down_chain_plan;
bool lie_qwen_hc_down_chain_plan_make(const lie_qwen_hc_down_chain_bindings *,
 lie_qwen_hc_down_chain_plan *);
/* Private fixed-caller numerical plan: exactly2048rows, original F16 inputs,
 * both F32/F16 publications. Reuse the full chain span/alias checks. This is
 * not semantic admission: model owners must also prove ordinary prefill.
 * Unsupported rows/tails retain the generic chain. Refusal preserves out. */
bool lie_qwen_hc_down_fixed_surface_plan_make(
 const lie_qwen_hc_down_chain_bindings *,lie_qwen_hc_down_chain_plan *);
/* Semantic ordinary-prefill scope is supplied by the owning request/session;
 * row count alone never admits decode, MTP or batched-session calls. */
bool lie_qwen_hc_down_chain_eligible(const lie_qwen_hc_projection_request *,
 bool ordinary_prefill);
/* Unselected half-publication candidate. The owner must supply qualified
 * ordinary-prefill semantics and report every activated-F32 observer. Only
 * resolved epilogues that consume the existing half low-rank rows qualify.
 * This does not allocate, enqueue, publish or enable a model route. */
bool lie_qwen_hc_down_half_only_eligible(const lie_qwen_hc_projection_request *,
 bool ordinary_prefill,lie_qwen_hc_epilogue_kind consumer,
 bool activated_f32_observed);

/* Private model-composition scope. Only the direct single-session owner may
 * supply batched=false. Original batch paths keep the NULL/default scope. */
typedef struct {
 uint32_t prefix,rows,capacity;
 bool prefill,mtp,speculative,batched,vision,steering,observed;
} lie_qwen_hc_half_only_scope;
bool lie_qwen_hc_half_only_model_eligible(
 const lie_qwen_hc_projection_request *,lie_qwen_hc_epilogue_kind,
 const lie_qwen_hc_half_only_scope *);

#ifdef __cplusplus
}
#endif
#endif
