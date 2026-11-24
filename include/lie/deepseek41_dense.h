/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_DENSE_H
#define LIE_DEEPSEEK41_DENSE_H
#include "lie/deepseek41_device.h"
#include "lie/gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t inputs, outputs, rows, groups, type;
    bool round_bf16;
} lie_deepseek41_dense_request;

typedef struct {
    size_t input_bytes, output_bytes, weight_bytes, weight_row_bytes, shared_bytes;
    size_t weight_alignment;
    lie_gpu_launch_grid grid;
} lie_deepseek41_dense_plan;

typedef struct {
    lie_deepseek41_device_span input, weights, output;
} lie_deepseek41_dense_buffers;

/* Weights are grouped row-major [groups][outputs][inputs], with native
 * GGUF type encoding within each row. Activations are F32 token-major.
 * inputs and outputs are per group. */
bool lie_deepseek41_dense_plan_make(const lie_deepseek41_dense_request *, lie_deepseek41_dense_plan *);
bool lie_deepseek41_dense_bind(const lie_deepseek41_dense_request *,
    const lie_deepseek41_dense_buffers *, lie_deepseek41_dense_plan *);
bool lie_hip_deepseek41_dense(const lie_deepseek41_dense_request *,
    const lie_deepseek41_dense_buffers *, void *stream);

typedef struct {
    uint32_t width, rows;
    bool weighted, round_bf16;
} lie_deepseek41_rms_request;

typedef struct {
    size_t data_bytes, weight_bytes;
    lie_gpu_launch_grid grid;
} lie_deepseek41_rms_plan;

/* RMS input and output may share the same complete span. Partial overlap
 * and overlap with optional weights are refused. */
bool lie_deepseek41_rms_bind(const lie_deepseek41_rms_request *,
    const lie_deepseek41_dense_buffers *, lie_deepseek41_rms_plan *);
bool lie_hip_deepseek41_rms(const lie_deepseek41_rms_request *,
    const lie_deepseek41_dense_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
