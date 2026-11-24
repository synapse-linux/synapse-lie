/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ATTENTION_H
#define LIE_DEEPSEEK41_ATTENTION_H
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t start, rows, heads;
    uint32_t raw_rows, raw_capacity, raw_ring_start;
    uint32_t compressed_rows, ratio, selected_stride;
    bool prefill;
} lie_deepseek41_attention_request;

typedef struct {
    lie_deepseek41_device_span queries, raw_kv, compressed_kv, selected, sinks, output, sorted;
} lie_deepseek41_attention_buffers;

typedef struct {
    size_t query_bytes, raw_bytes, compressed_bytes, selected_bytes, sink_bytes, sorted_bytes;
    lie_gpu_launch_grid attention, sort;
} lie_deepseek41_attention_plan;

typedef struct {
    uint32_t raw_first, raw_count, compressed_visible;
} lie_deepseek41_attention_bounds;

/* Raw KV holds the consecutive suffix ending at start + rows, arranged
 * from raw_ring_start modulo raw_capacity. Each row holds one shared
 * 512-element key/value vector. Compressed KV is in ascending position
 * order. Ratio zero means there is no compressed KV.
 *
 * Queries and output are token-major, then head-major. The optional
 * selection has selected_stride uint32_t IDs per token. In prefill,
 * rows with fewer than 512 visible compressed positions have only their
 * visible IDs initialized by the selection stage. Each sink contributes
 * to the softmax denominator and has zero value. Output is F32 before the
 * model's BF16 and inverse RoPE stage. */
bool lie_deepseek41_attention_plan_make(const lie_deepseek41_attention_request *,
    lie_deepseek41_attention_plan *out);
bool lie_deepseek41_attention_bind(const lie_deepseek41_attention_request *,
    const lie_deepseek41_attention_buffers *, lie_deepseek41_attention_plan *out);

/* All spans are borrowed until the caller's stream completes. Any failure
 * after enqueue requires stream retirement before sharing the buffers. */
bool lie_hip_deepseek41_attention(const lie_deepseek41_attention_request *,
    const lie_deepseek41_attention_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
