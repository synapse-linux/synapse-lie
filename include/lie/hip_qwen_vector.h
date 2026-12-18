/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_VECTOR_H
#define LIE_HIP_QWEN_VECTOR_H
#include "lie/qwen_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed spans/stream. Existing HIP last-error statuses:0 success,-1 invalid,
 * -2 quantize enqueue error,-3 vector enqueue error. No allocation/drain. */
/* Generic quantizer preserves enqueue-only status; its caller owns the exact
 * original HIP last-error query. */
bool lie_hip_qwen_quantize_q8_1_enqueue(const float *,void *,const lie_qwen_q8_1_view *,void *);
int lie_hip_qwen_quantize_q8_1(const float *,void *,size_t rows,size_t k,void *);
/* Native profile: donor sum transport; unchanged geometry and rounding. */
bool lie_hip_qwen_quantize_q8_1_native_enqueue(const float *,void *,const lie_qwen_q8_1_view *,void *);
int lie_hip_qwen_quantize_q8_1_native(const float *,void *,size_t rows,size_t k,void *);
int lie_hip_qwen_q8_vector(const void *weights,const void *gate,const void *input,
    float *output,size_t m,size_t rows,size_t k,void *stream);
/* Q2 wide target only. The caller has already staged all Q8_1 rows. */
int lie_hip_qwen_q8_target_output(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,void *stream);
/* Isolated one-tile Q2/Q4 MTP verification, same staged input and limits. */
int lie_hip_qwen_q8_target_output_biased(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,void *stream);
/* Fixed gfx1151 gate/up with padded Q8_1 output. The original shared-down
 * vector consumes the borrowed output on the same stream. */
int lie_hip_qwen_shared_gate_pack(const void *up,const void *gate,const void *input,
    void *packed,void *stream);
int lie_hip_qwen_q8_vector_cache(const void *weights,const void *gate,const void *input,
    float *output,size_t m,size_t rows,size_t k,void *stream);
int lie_hip_qwen_q8_vector_native(const void *weights,const void *gate,const void *input,
    float *output,size_t m,size_t rows,size_t k,void *stream);
/* Same native arithmetic, independent rows per workgroup. Borrowed Q8_0
 * weights/Q8_1 input; invalid phase/shape/pointers return -1 without enqueue. */
int lie_hip_qwen_q8_vector_row_waves(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,uint32_t waves,void *stream);
/* Borrowed spans, explicit semantic AR phase. Same status/ownership as the
 * row-wave diagnostic, but a single original row wave per block. */
int lie_hip_qwen_q8_vector_lookahead(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,uint32_t steps,void *stream);
/* Diagnostic specialization of the selected depth10 AR leaf: constant K2560,
 * unchanged original Q8_0/Q8_1 bits and scalar accumulation/reduction order. */
#if defined(LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC) && LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC
int lie_hip_qwen_q8_vector_fixed_k(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,void *stream);
#endif
/* Qualified singleton AR input route, exact product/FMA/reduction order.
 * The shared caller supplies ordinary non-MTP semantics and native fallbacks. */
#if (defined(LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) && LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) || \
    (defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC)
int lie_hip_qwen_q8_vector_k_cooperative(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,void *stream);
/* Normal qualified CU delivery. The shared semantic caller still excludes
 * MTP, prefill and multiple rows; unsupported shapes retain the native entry. */
int lie_hip_qwen_q8_vector_k_cooperative_automatic(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,void *stream);
#endif
/* Diagnostic8-row group, same borrowed spans/status. shared=false is its
 * geometry-matched global-input control; shared=true stages exact input bits. */
int lie_hip_qwen_q8_vector_shared_input(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,bool shared,void *stream);
/* Same original32lane row reduction, independent output rows reuse input
 * registers. No block barrier, allocation, packing or host drain. */
int lie_hip_qwen_q8_vector_register_rows(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,uint32_t output_rows,void *stream);
#ifdef __cplusplus
}
#endif
#endif
