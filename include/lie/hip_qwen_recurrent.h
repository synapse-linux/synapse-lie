/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_RECURRENT_H
#define LIE_HIP_QWEN_RECURRENT_H
#include "lie/qwen_recurrent.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed GPU spans and existing ordered stream. No allocation or host wait.
 * PLE/GDN/restore are enqueue-only; batch retains its one HIP last-error query.
 * Q8 output takes priority over F16, then F32, exactly as before. */
bool lie_hip_qwen_ple_gate(const float *key, const float *query, const float *value, float *gated,
                           uint32_t rows, uint32_t hidden, uint32_t streams, void *stream);
bool lie_hip_qwen_ple_conv(const float *input, const float *weights, float *history, float *scratch,
                           float *output, lie_qwen_rollback_rows snapshots, uint32_t rows,
                           uint32_t channels, uint32_t kernel, uint32_t dilation, void *stream);
bool lie_hip_qwen_ple_inject(float *residual, const float *gated, const float *conv, size_t count,
                             void *stream);
bool lie_hip_qwen_gdn_restore(float *state, lie_qwen_rollback_rows snapshots, uint32_t keep,
                              uint32_t k_heads, uint32_t v_heads, void *stream);
bool lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *bindings, uint32_t rows, uint32_t k_heads,
                      uint32_t v_heads, uint32_t dim, uint32_t kernel, bool row_split,
                      bool convolved, void *stream);
/* Same bindings/sequence, explicit diagnostic delivery selection (4 or 8). */
bool lie_hip_qwen_gdn_window(const lie_qwen_gdn_bindings *bindings, uint32_t rows,
    uint32_t k_heads, uint32_t v_heads, uint32_t dim, uint32_t kernel,
    bool row_split, bool convolved, uint32_t window, void *stream);
/* Full-head prefill diagnostic; no global raw output, borrowed buffers only. */
#if defined(LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC) && LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC
bool lie_hip_qwen_gdn_fused_half(const lie_qwen_gdn_bindings *,uint32_t rows,
    uint32_t k_heads,uint32_t v_heads,uint32_t dim,uint32_t kernel,
    bool row_split,bool convolved,void *stream);
#endif
#if defined(LIE_QWEN_GDN_PREFILL_FUSED_GFX1151) && LIE_QWEN_GDN_PREFILL_FUSED_GFX1151
/* Opt-in F16 prefill fusion over convolved input. Refuses before enqueue. */
bool lie_hip_qwen_gdn_prefill_fused(const lie_qwen_gdn_bindings *, uint32_t rows,
    uint32_t k_heads, uint32_t v_heads, uint32_t dim, uint32_t kernel,
    bool row_split, bool convolved, void *stream);
#endif
/* Exact PP2048 convolved input, no snapshots. F16 output is Panel16. */
bool lie_hip_qwen_gdn_prefill_panel16(const lie_qwen_gdn_bindings *,
    bool row_split, void *stream);
/* Matching interior-only projection. Consume raw boundary rows before
 * publishing the next convolution history. */
bool lie_hip_qwen_gdn_prefill_boundary_panel16(const lie_qwen_gdn_bindings *,
    bool row_split, void *stream);
bool lie_hip_qwen_gdn_batch(const lie_qwen_gdn_batch_item *items, uint32_t count,
                            uint32_t max_tokens, uint32_t active,
                            const lie_qwen_gdn_batch_parameters *parameters, void *stream);
/* Complete Q2 pairs only, two to eight sessions. Bind each live row with
 * lie_qwen_gdn_pair_bind before submitting the mapped descriptors. */
bool lie_hip_qwen_gdn_pair_batch(const lie_qwen_gdn_batch_item *items, uint32_t count,
                                 uint32_t active, const lie_qwen_gdn_batch_parameters *parameters,
                                 void *stream);
#ifdef __cplusplus
}
#endif
#endif
