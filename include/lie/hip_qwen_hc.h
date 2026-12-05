/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_HC_H
#define LIE_HIP_QWEN_HC_H
#include "lie/qwen_hc.h"
#include "lie/qwen_hc_moe_next.h"
#include "lie/qwen_hc_q8_norm_view.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans and the caller's ordered stream. No allocation,
 * synchronization or representation change. False rejects an invalid binding.
 * Enqueue-only functions do not consume HIP last-error; deferred/reconstruct
 * preserve the original queries, including both mix-deferred query points. */
bool lie_hip_qwen_hc_mix(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, uint32_t n_tokens,
                   uint32_t hidden, uint32_t streams,
                   void* stream_handle);
bool lie_hip_qwen_hc_mix_vec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       uint32_t n_tokens, uint32_t hidden,
                       uint32_t streams, void* stream_handle);
bool lie_hip_qwen_hc_mix_f16(const void* xn_buffer, const float* gate,
                          const float* inject_w, float* mixed,
                          void* mixed_half_buffer, void* mixed_q8, float* inject,
                          uint32_t n_tokens, uint32_t hidden,
                          void* stream_handle);
bool lie_hip_qwen_hc_combine(float* res, const float* block_out, const float* inject,
               uint32_t inject_parts, const float* gamma, float* xn,
               uint32_t n_tokens, uint32_t hidden,
               uint32_t streams, float eps, void* stream_handle,
               bool decode);
bool lie_hip_qwen_hc_combine_f32_half(float* res, const float* block_out, const float* inject,
                      uint32_t inject_parts, const float* gamma, float* xn,
                      void* norm_half_buffer, uint32_t n_tokens,
                      uint32_t hidden, uint32_t streams, float eps,
                      void* stream_handle);
/* Retained native entry for internal matched qualification. */
/* Materialized prefill only, hidden2560/streams4/three parts. Retains F32/half
 * publications and emits the NEXT mixer's ordered partials. next_inject may
 * equal inject when their shapes match; next_w never aliases either output.
 * Callers must bind mixer identity/generation before skipping its old consumer. */
bool lie_hip_qwen_hc_combine_next_inject(float* res, const float* block_out,
    const float* inject, const float* gamma, float* xn, void* norm_half,
    const float* next_weights, float* next_inject, uint32_t rows,
    uint32_t hidden, uint32_t streams, uint32_t parts, float eps, void* stream);
/* Exact F32 view, component-qualified but model diagnostic only. Validation
 * precedes enqueue. A HIP failure after an accepted launch requires propagating
 * failure; the owner must never retry the materialized producer on mutated res. */
bool lie_hip_qwen_hc_q8_norm_view_produce(const lie_qwen_hqv_binding *,float eps,
    void *stream);
/* R352 exact component, private model comparison only. Same span validation,
 * enqueue/error semantics and one-use owner as the native normalized view. */
bool lie_hip_qwen_hc_q8_norm_view_register_even_produce(
    const lie_qwen_hqv_binding *,float eps,void *stream);
bool lie_hip_qwen_hc_combine_f32_half_native(float* res,
                      const float* block_out, const float* inject,
                      uint32_t inject_parts, const float* gamma, float* xn,
                      void* norm_half_buffer, uint32_t n_tokens,
                      uint32_t hidden, uint32_t streams, float eps,
                      void* stream_handle);
/* Explicit internal gfx1151 qualification entry.
 * Same residual/F32 norm/F16 norm, ascending partial sum and existing barrier.
 * Enqueue-only; allocation/synchronization remain with the stream owner. */
bool lie_hip_qwen_hc_combine_f32_half_wave_scale(float* res,
                      const float* block_out, const float* inject,
                      uint32_t inject_parts, const float* gamma, float* xn,
                      void* norm_half_buffer, uint32_t n_tokens,
                      uint32_t hidden, uint32_t streams, float eps,
                      void* stream_handle);
bool lie_hip_qwen_hc_moe_f32(float* res, const float* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     uint32_t gate_stride, uint32_t used,
                     const float* inject, uint32_t inject_parts,
                     const float* gamma, float* xn, uint32_t n_tokens,
                     uint32_t hidden, uint32_t streams, float eps,
                     void* stream_handle);
bool lie_hip_qwen_hc_moe_f32_half(float* res, const float* expert_out,
                         const float* weights, const float* shared_out,
                         const float* gate, uint32_t gate_stride,
                         uint32_t used, const float* inject,
                         uint32_t inject_parts, const float* gamma,
                         float* xn, uint32_t n_tokens,
                         uint32_t hidden, uint32_t streams, float eps,
                         void* stream_handle, void* norm_half_buffer);
bool lie_hip_qwen_hc_moe_f16(float* res, const void* expert_out_buffer, const float* weights,
                     const float* shared_out, const float* gate,
                     uint32_t gate_stride, uint32_t used,
                     const float* inject, uint32_t inject_parts,
                     const float* gamma, void* xn_buffer, void* xn_q8,
                     uint32_t n_tokens, uint32_t hidden,
                     uint32_t streams, float eps, void* stream_handle);
bool lie_hip_qwen_hc_combine_f16(float* res, const float* block_out, const float* inject,
                  uint32_t inject_parts, const float* gamma, void* xn_buffer,
                  void* xn_q8, uint32_t n_tokens, uint32_t hidden,
                  uint32_t streams, float eps, void* stream_handle);
bool lie_hip_qwen_hc_deferred_f32(float* res, const float* expert_out,
                              const float* weights, const float* shared_out,
                              const float* gate, uint32_t gate_stride,
                              uint32_t used, const float* inject,
                              uint32_t inject_parts, const float* gamma,
                              float* norm_scales, uint32_t n_tokens,
                              uint32_t hidden, uint32_t streams,
                              float eps, void* stream_handle,
                              void* norm_half_buffer);
bool lie_hip_qwen_hc_reconstruct(const float* residual, const float* scales,
                       const float* gamma, float* out, uint32_t tokens,
                       void* stream_handle);
bool lie_hip_qwen_hc_mix_deferred(const void* up, const void* low_rank_buffer, const float* xn,
                       const float* inject_w, float* mixed, void* mixed_half_buffer,
                       float* inject, uint32_t n_tokens,
                       uint32_t hidden, uint32_t rank,
                       void* stream_handle, const float* norm_scales,
                       const float* norm_gamma);
bool lie_hip_qwen_hc_deferred_half(float* res, const void* expert_out_buffer,
                              const float* weights, const float* shared_out,
                              const float* gate, uint32_t gate_stride,
                              uint32_t used, const float* inject,
                              uint32_t inject_parts, const float* gamma,
                              float* norm_scales, uint32_t n_tokens,
                              uint32_t hidden, uint32_t streams,
                              float eps, void* stream_handle,
                              void* norm_half_buffer);
/* Deferred half-MoE producer plus next F32 injection. Returns false before
 * enqueue for an unsupported binding; accepted enqueues use the caller's
 * ordinary HIP error/stream checks. Never retry a mutated residual. */
bool lie_hip_qwen_hc_moe_next_inject(const lie_qwen_hc_moe_next_binding *binding,
                                   float eps, void *stream_handle);
/* Private component-to-model qualification; same borrowed binding, four
 * barriers and enqueue-only error contract as the selected parent above. */
bool lie_hip_qwen_hc_moe_register_even(const lie_qwen_hc_moe_next_binding *binding,
                                     float eps, void *stream_handle);
bool lie_hip_qwen_hc_moe_half_resume(const lie_qwen_hc_moe_next_binding *binding,
    lie_qwen_hc_moe_next_buffer prior_row, lie_qwen_hc_moe_next_buffer prior_weights,
    float eps, void *stream_handle);
#ifdef __cplusplus
}
#endif
#endif
