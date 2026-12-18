/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_MOE_VECTOR_H
#define LIE_HIP_QWEN_MOE_VECTOR_H
#include "lie/qwen_moe_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Already-quantized original Q8_1 input; group scratch is caller-owned.
 * Borrowed device pointers/stream survive queued and graph users. No allocation,
 * synchronization, quantization or HIP last-error query is added here. */
bool lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *, const void *weights, const void *up,
                             const void *input, const int32_t *ids, int32_t *groups, float *out,
                             void *stream);
/* Only for an opted-in Q4 verification batch. Other geometries retain
 * ordinary dispatch. Same ownership and scratch initialization as above. */
bool lie_hip_qwen_moe_q4_gate_target(const lie_qwen_moe_vector_shape *, uint32_t experts,
                                     const void *gate, const void *up, const void *input,
                                     const int32_t *ids, int32_t *groups, float *out, void *stream);
/* Ordinary Q4 C1 fused gate/up into ten padded Q8_1 rows. Borrowed
 * input, output and expert IDs remain valid through stream completion. */
int lie_hip_qwen_moe_q4_gate_pack(const void *gate, const void *up,
    const void *input, const int32_t *ids, void *packed, void *stream);
/* A packed weight binding is explicit and never falls back to a raw reader.
 * The expert IDs are validated by the same caller as for the original path. */
bool lie_hip_qwen_moe_mxfp4_plane128(const lie_qwen_moe_vector_shape *, uint32_t experts,
                                    const void *weights, size_t weight_bytes,
                                    const void *input, const int32_t *ids, float *out,
                                    void *stream);
/* Raw wide Q4 verification down. False means no kernel was enqueued. */
bool lie_hip_qwen_moe_mxfp4_decode_rows4(const lie_qwen_moe_vector_shape *,
    const void *weights, const void *input, const int32_t *ids, float *out, void *stream);
/* Opt-in IQ2 fragment reuse, same borrowing and grouping contract. */
bool lie_hip_qwen_moe_iq2_fragment(const lie_qwen_moe_vector_shape *, const void *gate,
                                   const void *up, const void *input, const int32_t *ids,
                                   int32_t *groups, float *out, void *stream);
/* Borrow F32 input, route IDs and both scratch regions until stream completion. */
int lie_hip_qwen_moe_iq2_cohort(const lie_qwen_gated_experts_request *, const void *gate,
    const void *up, const float *input, const int32_t *ids, void *scratch,
    size_t scratch_bytes, float *out, void *stream);
/* Internal wave64 numerical entry, with the same borrowed contract. */
bool lie_hip_qwen_moe_batch_wave64(const void *gate, const void *up, const void *input,
                                   const int32_t *groups, float *out, uint32_t k, uint32_t rows,
                                   uint32_t used, uint32_t input_stride, void *stream);
#ifdef __cplusplus
}
#endif
#endif
