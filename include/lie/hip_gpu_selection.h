/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_SELECTION_H
#define LIE_HIP_GPU_SELECTION_H
#include "lie/gpu_selection.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_argmax(const float *logits, lie_gpu_argmax_candidate *scratch, int32_t *out,
                    uint32_t rows, uint32_t vocab, void *stream);
bool lie_hip_gather_candidates(const float *logits, const uint32_t *ids,
                               lie_gpu_argmax_candidate *out, uint32_t rows, uint32_t vocab,
                               void *stream);
bool lie_hip_topk_candidates(const float *logits, uint32_t *ids, uint32_t *scratch, float *scores,
                             uint32_t vocab, void *stream);
/* Borrowed graph-safe buffers, no allocation, last-error query or wait. */
#ifdef __cplusplus
}
#endif
#endif
