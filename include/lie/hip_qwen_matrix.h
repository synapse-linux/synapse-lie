/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_MATRIX_H
#define LIE_HIP_QWEN_MATRIX_H
#include "lie/qwen_blas.h"
#include "lie/qwen_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Vendor types stay private. Context/plan storage and lifetime are owned C17;
 * library-internal allocations are opaque, excluded from host metadata bytes. */
lie_status lie_hip_qwen_matrix_open(void *stream,const lie_matrix_runtime_options *,lie_matrix_runtime **,lie_error *);
bool lie_hip_qwen_hc_down_bk256_f16(const void *weights,const void *input,float *out,
    size_t rows,size_t m,size_t k,void *stream);
/* Diagnostic matched HC prefill pipeline: same original F16 operands and
 * two K16 chains, BK128/two LDS buffers versus BK256/one buffer. */
#if defined(LIE_QWEN_HC_HALF_STAGE_DIAGNOSTIC) && LIE_QWEN_HC_HALF_STAGE_DIAGNOSTIC
bool lie_hip_qwen_hc_down_half_stage_f16(const void *,const void *,float *,
    size_t batch,size_t m,size_t k,void *stream);
#endif
#if (defined(LIE_QWEN_HC_DOWN_CHAIN_ENABLED) && LIE_QWEN_HC_DOWN_CHAIN_ENABLED) || \
    (defined(LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC)
/* Successful enqueue only; caller retains completion and graph lifetimes. */
bool lie_hip_qwen_hc_down_silu_half(const lie_qwen_hc_down_chain_bindings *,
    void *stream);
#endif
#if defined(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC
/* Private: the caller proves no activated-F32 reader; half remains exact. */
bool lie_hip_qwen_hc_down_half_only(const lie_qwen_hc_down_chain_bindings *,
                                  void *stream);
#endif
#if defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC
/* Same complete HC-down/SiLU/half operator; final shared stage has no reuse. */
bool lie_hip_qwen_hc_down_silu_half_retired(
    const lie_qwen_hc_down_chain_bindings *, void *stream);
#endif
#if (defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED) || \
    (defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC)
/* Qualified caller constants only; unchanged tile, arithmetic and outputs. */
bool lie_hip_qwen_hc_down_fixed_surface(
    const lie_qwen_hc_down_chain_bindings *,void *stream);
#endif
#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED
/* The paired Q4 producer owns the 32-token input layout. */
bool lie_hip_qwen_hc_down_panel32(const lie_qwen_hc_down_chain_bindings *,void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
