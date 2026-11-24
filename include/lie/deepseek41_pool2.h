/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_POOL2_H
#define LIE_DEEPSEEK41_POOL2_H
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t width, start, rows;
} lie_deepseek41_pool2_request;

typedef struct {
    lie_deepseek41_device_span kv, scores, previous_kv, previous_scores, output;
} lie_deepseek41_pool2_buffers;

typedef struct {
    /* carry_row is an input row index, or UINT32_MAX when carry is unchanged. */
    uint32_t pairs, output_at, carry_row;
    size_t input_bytes, carry_bytes, output_bytes;
    lie_gpu_launch_grid pool, carry;
} lie_deepseek41_pool2_plan;

/* Derive ratio-two visibility and carry from the physical frontier.
 * Refusal leaves *out unchanged. Binding validates sizes and disjoint spans.
 * Output is a slice beginning at output_at, in the caller's compressed cache. */
bool lie_deepseek41_pool2_plan_make(const lie_deepseek41_pool2_request *, lie_deepseek41_pool2_plan *);
bool lie_deepseek41_pool2_bind(const lie_deepseek41_pool2_request *,
    const lie_deepseek41_pool2_buffers *, lie_deepseek41_pool2_plan *);

/* Prior carry must match the request frontier. All spans and the stream are
 * borrowed. The queued pool precedes the carry update. Advance the session
 * frontier only after both complete. Failure after enqueue is fatal for
 * this stream's forward pass and requires retirement before reuse. */
bool lie_hip_deepseek41_pool2(const lie_deepseek41_pool2_request *,
    const lie_deepseek41_pool2_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
