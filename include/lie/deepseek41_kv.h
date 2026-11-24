/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_KV_H
#define LIE_DEEPSEEK41_KV_H
#include "lie/deepseek41_attention.h"
#include "lie/deepseek41_config.h"
#include "lie/deepseek41_kv_publish.h"
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t ratio, owner, index_layer;
    bool publishes_compressed, selects_indices;
    uint32_t compressed_capacity;
    size_t ring_bytes, compressed_bytes, index_bytes, carry_bytes;
} lie_deepseek41_kv_layer;

/* The raw ring belongs to this layer. A compressed/index cache and its
 * ratio-two carry belong to the owner group, so allocate them once per
 * group. Before the first compressed layer, owner and index_layer are
 * UINT32_MAX and the corresponding byte counts are zero. */
bool lie_deepseek41_kv_layer_make(const lie_deepseek41_config *, uint32_t layer,
    uint32_t context, lie_deepseek41_kv_layer *out);

typedef struct {
    uint32_t start, rows;
    bool prefill, compressed_layer;
} lie_deepseek41_kv_raw_request;

typedef struct {
    size_t source, destination, bytes;
} lie_deepseek41_kv_copy;

typedef struct {
    size_t projected_bytes, ring_bytes, prefill_bytes;
    uint32_t visible_rows, visible_capacity, visible_start;
    lie_deepseek41_kv_copy read_ring[2], publish_projected, write_ring[2];
} lie_deepseek41_kv_raw_plan;

typedef struct {
    lie_deepseek41_device_span projected, ring, prefill;
} lie_deepseek41_kv_raw_buffers;

typedef struct {
    lie_deepseek41_kv_layer layer;
    lie_deepseek41_kv_raw_request raw;
    lie_deepseek41_kv_publish_request publish;
    lie_deepseek41_attention_request attention;
    bool refresh_selection;
} lie_deepseek41_attention_layer_plan;

/* Resolve the cache and selection requests for one model layer. A zero
 * publish.rows means the layer borrows the cache from its owner. An
 * unchanged selection comes from layer.index_layer for this batch. */
bool lie_deepseek41_attention_layer_plan_make(const lie_deepseek41_config *,
    uint32_t layer, uint32_t context, uint32_t start, uint32_t rows,
    uint32_t heads, bool prefill, lie_deepseek41_attention_layer_plan *out);

bool lie_deepseek41_kv_raw_plan_make(const lie_deepseek41_kv_raw_request *,
    lie_deepseek41_kv_raw_plan *out);
bool lie_deepseek41_kv_raw_bind(const lie_deepseek41_kv_raw_request *,
    const lie_deepseek41_kv_raw_buffers *, lie_deepseek41_kv_raw_plan *out);

/* Prepare rotates and FP8-rounds the projected KV in place. Decode
 * publishes immediately into the ring. Prefill produces a chronological
 * read view and keeps the ring intact until finish. Enqueue finish on
 * the same stream after the attention reads. Advance a session frontier
 * after the complete forward pass succeeds. Retire a partially enqueued
 * pass before reusing its buffers. */
bool lie_hip_deepseek41_kv_raw_prepare(const lie_deepseek41_kv_raw_request *,
    const lie_deepseek41_kv_raw_buffers *, void *stream);
bool lie_hip_deepseek41_kv_raw_finish(const lie_deepseek41_kv_raw_request *,
    const lie_deepseek41_kv_raw_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
