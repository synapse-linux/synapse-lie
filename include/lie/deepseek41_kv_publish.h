/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_KV_PUBLISH_H
#define LIE_DEEPSEEK41_KV_PUBLISH_H
#include "lie/deepseek41_pool2.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t start, rows, ratio;
} lie_deepseek41_kv_publish_request;

typedef struct {
    lie_deepseek41_device_span projected_kv, projected_scores, previous_kv, previous_scores;
    lie_deepseek41_device_span latent, index_keys, latent_norm, index_projection, index_norm;
    lie_deepseek41_device_span compressed_cache, index_cache;
} lie_deepseek41_kv_publish_buffers;

typedef struct {
    uint32_t first, rows, frontier;
    size_t projected_bytes, score_bytes, carry_bytes, latent_bytes, index_bytes;
    size_t norm_bytes, projection_bytes, index_norm_bytes;
    size_t latent_offset, index_offset, compressed_cache_bytes, index_cache_bytes;
} lie_deepseek41_kv_publish_plan;

/* Only a KV owner calls publication. projected_kv holds the compressor's
 * F32 output. Ratio two also uses projected_scores and both carry rows.
 * The norm scales are F32 and the index projection is row-major F16.
 * The cache arrays start at compressed position zero. */
bool lie_deepseek41_kv_publish_plan_make(const lie_deepseek41_kv_publish_request *,
    lie_deepseek41_kv_publish_plan *out);
bool lie_deepseek41_kv_publish_bind(const lie_deepseek41_kv_publish_request *,
    const lie_deepseek41_kv_publish_buffers *, lie_deepseek41_kv_publish_plan *out);

/* Completes the compressed and index key transforms on the given stream.
 * Keep all buffers alive until completion. Commit both cache frontiers
 * together after completion. Retire the forward pass if enqueue fails. */
bool lie_hip_deepseek41_kv_publish(const lie_deepseek41_kv_publish_request *,
    const lie_deepseek41_kv_publish_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
