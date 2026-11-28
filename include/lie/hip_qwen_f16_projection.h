/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_F16_PROJECTION_H
#define LIE_HIP_QWEN_F16_PROJECTION_H
#include "lie/qwen_f16_projection.h"
#include "lie/qwen_device_rope.h"
#include "lie/qwen_hc_mix_parallel.h"
#include "lie/qwen_hc_q8_norm_view.h"
#include "lie/qwen_hc_state.h"
#include "lie/qwen_ssm_component.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All pointers/stream are borrowed device objects. The owner retains capacity,
 * alignment, lifetime and completion checks. These functions only enqueue;
 * there is no allocation, synchronization, CPU forward or format conversion. */
typedef struct {
    const float *q_gamma,*k_gamma;
    float *query,*gate;
    void *keys,*values; /* F16 KV */
    const uint32_t *position;
    float theta,eps;
    const lie_qwen_device_rope *rope;
} lie_qwen_attention_projection_output;
bool lie_hip_qwen_dense_f16(const void *weights,const void *half_input,float *out,
    size_t rows,size_t m,size_t k,void *stream);
/* Diagnostic plain-output geometry over original Q8_0 weights/F16 input.
 * Unsupported valid shapes retain native geometry. false rejects a bad
 * binding before enqueue; true is enqueue only. No allocation or host drain. */
bool lie_hip_qwen_dense_f16_output_variant(bool tile128,const void *weights,
    const void *half_input,float *out,size_t rows,size_t m,size_t k,void *stream);
bool lie_hip_qwen_unquantized_f16(const void *weights,const void *half_input,float *out,
    size_t rows,size_t m,size_t k,void *stream);
bool lie_hip_qwen_f16_attention(const void *weights,const void *half_input,
    const lie_qwen_attention_projection_output *,uint32_t rows,void *stream);
/* Same borrowed descriptor, enqueue-only status and numerical body. The
 * shared C17 caller selects qualified ordinary2048-row prefill; other rows,
 * phases and targets keep native. Failure is sticky: never retry a launch. */
bool lie_hip_qwen_f16_attention_fixed_surface(const void *weights,
    const void *half_input,const lie_qwen_attention_projection_output *,
    uint32_t rows,void *stream);
/* Initial PP2048 with full K/V preparation and only the final Q/gate tile. */
bool lie_hip_qwen_q4_final_qkv_tiles(const void *weights, const void *half_input,
    const lie_qwen_attention_projection_output *, void *stream);
/* MIX_Q8: Q8_0 weights + F16 xn. RAW/RAW_Q8: F16 weights + F32 xn.
 * Every form uses F16 low_rank. Half/Q8 mixed side outputs are optional except
 * RAW_Q8 requires mixed_q8. Inject partials require output only when weights
 * are present. Error-query order is retained by each original specialization. */
bool lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *up,
    const void *low_rank,const void *xn,const float *inject_weights,float *mixed,
    void *mixed_half,void *mixed_q8,float *inject,uint32_t rows,uint32_t hidden,
    uint32_t rank,void *stream);
/* Complete binding matches the adjacent producer; down reads finish on the
 * same stream before this consumer may overwrite the shared half arena. */
bool lie_hip_qwen_hc_q8_norm_view_mix(const lie_qwen_hqv_binding *,void *stream);
#if defined(LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC
/* Qualification-only current-view publication. Same borrowed C17 contract;
 * no production selector or additional precision conversion. True is enqueue
 * only; false after enqueue is sticky and must never cause a native retry. */
bool lie_hip_qwen_hc_q8_norm_view_mix_parallel(const lie_qwen_hqv_binding *,void *stream);
#endif
/* Qualified component, internal model diagnostic until whole-model admission.
 * Validate borrowed ranges before enqueue. false after an accepted launch is
 * a HIP error: the owner must propagate it, never retry a fallback. */
bool lie_hip_qwen_hc_mix_parallel(const lie_qwen_hmp_binding *,void *stream);
bool lie_hip_qwen_f16_ssm(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
/* Publish only the fixed PP2048 F16 panel. The loan is usable by the
 * adjacent SSM and alpha/beta launches on this stream. */
bool lie_hip_qwen_hc_pack_ssm_input(const void *up, const void *low,
    const lie_qwen_hc_norm_state *, void *packed, void *stream);
bool lie_hip_qwen_f16_ssm_packed(const lie_qwen_ssm_packed_binding *, void *stream);
/* The paired boundary-aware GDN consumes the omitted convolution rows. */
bool lie_hip_qwen_f16_ssm_packed_interior(const lie_qwen_ssm_packed_binding *, void *stream);
/* Q8_0 M2560/K6144 projection over the matching PP2048 GDN loan. */
bool lie_hip_qwen_ssm_project_panel16(const void *weights, const void *panel,
    float *out, void *stream);
/* Unpromoted same-arithmetic prefill output tile; original entry uses false. */
bool lie_hip_qwen_f16_ssm_variant(bool tile128,const void *weights,
    const void *half_input,const float *conv_weights,const float *history,
    float *qkv,float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void *stream);
/* Same borrowed spans/stream and enqueue-only status as the original SSM.
 * The schedule is an opt-in diagnostic; history and convolution are unchanged. */
bool lie_hip_qwen_f16_ssm_schedule(lie_qwen_ssm_schedule,const void *weights,
    const void *half_input,const float *conv_weights,const float *history,
    float *qkv,float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void *stream);
#if defined(LIE_QWEN_SSM_GROUP4_DIAGNOSTIC) && LIE_QWEN_SSM_GROUP4_DIAGNOSTIC
/* Synthetic-only requalification of grid ordering; no normal model selector. */
bool lie_hip_qwen_f16_ssm_group4(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
#endif
#if defined(LIE_QWEN_SSM_WAVE16_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE16_DIAGNOSTIC
/* Narrow synthetic-only route. False refuses unsupported bindings before
 * enqueue; true is borrowed-buffer enqueue only, not completion. */
bool lie_hip_qwen_f16_ssm_wave16(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
#endif
#if defined(LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC) && LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC
/* Synthetic-only current-input-stage loading; same original numerical path.
 * Borrowed spans, no allocation; true is enqueue only, not completion. */
bool lie_hip_qwen_f16_ssm_input_late(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
#endif
#if defined(LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC
/* Synthetic-only larger-feature tile over original Q8/F16 operands.
 * Borrowed spans, no allocation; true is enqueue only, not completion. */
bool lie_hip_qwen_f16_ssm_feature_reuse(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
#endif
#if defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
/* Standalone exact2048-token mask qualification. Borrowed-buffer enqueue only;
 * the generic/tail route and normal model selector remain unchanged. */
bool lie_hip_qwen_f16_ssm_full_tokens(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
