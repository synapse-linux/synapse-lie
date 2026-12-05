/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_TOKEN_OPS_H
#define LIE_HIP_QWEN_TOKEN_OPS_H
#include "lie/qwen_token_ops.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_embed(const void *table, uint32_t storage, const int32_t *tokens, float *output,
                        uint32_t rows, uint32_t hidden, uint32_t streams, void *stream);
bool lie_hip_qwen_rms(const float *input, const float *gamma, float *output, uint32_t rows,
                      uint32_t dim, uint32_t groups, float eps, void *stream);
bool lie_hip_qwen_router(const float *logits, uint32_t stride, int32_t *ids, float *weights,
                         uint32_t rows, uint32_t experts, uint32_t used, void *stream);
/* F16 [513,2560], one AR row, 512 experts and top 10. The executor owns the
 * zero-initialized publication counter on this stream. Consecutive launches
 * and graph replays must be ordered on that stream. Retains the shared gate
 * as logits[512]. A true return reports enqueue, not completion. */
bool lie_hip_qwen_router_fused_c1(const void *weights, const float *input, float *logits,
    int32_t *ids, float *probabilities, uint32_t *retired, void *stream);
bool lie_hip_qwen_expert_counts(const int32_t *ids, uint32_t *counts, uint32_t rows,
                                uint32_t experts, uint32_t used, void *stream);
bool lie_hip_qwen_moe_epilogue(lie_qwen_token_operation, const void *experts, const float *weights,
                               const float *shared, const float *gate, uint32_t stride, float *out,
                               uint32_t rows, uint32_t used, uint32_t dim, void *stream);
bool lie_hip_qwen_mtp_hidden(const float *base, const float *alt, const int32_t *row, float *out,
                             uint32_t rows, uint32_t width, void *stream);
bool lie_hip_qwen_mtp_embed(const float *embedding, float *residual, uint32_t rows, uint32_t hidden,
                            uint32_t streams, void *stream);
/* All views/stream borrowed; enqueue-only, no last-error query or wait. */
#ifdef __cplusplus
}
#endif
#endif
