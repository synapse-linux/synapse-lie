/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ACTIVATION_H
#define LIE_DEEPSEEK41_ACTIVATION_H
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LIE_DEEPSEEK41_BF16 = 0,
    LIE_DEEPSEEK41_FP8_E8M0,
    LIE_DEEPSEEK41_FP4_E8M0,
    LIE_DEEPSEEK41_FP4_E4M3
} lie_deepseek41_activation_format;

typedef struct {
    uint32_t width, rows;
    lie_deepseek41_activation_format format;
} lie_deepseek41_activation_request;

typedef struct {
    uint32_t width, heads, rows, start, stride;
    bool compressed, inverse, round_before_rotation;
} lie_deepseek41_rope_request;

typedef struct {
    size_t bytes;
    uint32_t block;
    lie_gpu_launch_grid grid;
} lie_deepseek41_activation_plan;

typedef struct {
    size_t bytes;
    lie_gpu_launch_grid grid, round;
    float frequencies[LIE_DEEPSEEK41_ROTARY_WIDTH / 2u];
} lie_deepseek41_rope_plan;

/* Quantization rounds in place and keeps the original F32 storage.
 * RoPE rotates only the last 64 values of each head. Set
 * round_before_rotation for the original attention output boundary. */
bool lie_deepseek41_activation_plan_make(const lie_deepseek41_activation_request *,
    lie_deepseek41_activation_plan *out);
bool lie_deepseek41_rope_plan_make(const lie_deepseek41_rope_request *, lie_deepseek41_rope_plan *out);
bool lie_deepseek41_activation_span_valid(lie_deepseek41_device_span, size_t bytes);
bool lie_hip_deepseek41_quantize(const lie_deepseek41_activation_request *,
    lie_deepseek41_device_span, void *stream);
bool lie_hip_deepseek41_rope(const lie_deepseek41_rope_request *,
    lie_deepseek41_device_span, void *stream);
#ifdef __cplusplus
}
#endif
#endif
