/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q8_STAGE_H
#define LIE_HIP_QWEN_Q8_STAGE_H
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* The C17 stage plan defines shape/layout and required output bytes. Borrowed
 * device spans/stream; no allocation, CPU forward or synchronization. Supported
 * nonempty shapes enqueue the preserved quantization/fused-SwiGLU kernels.
 * true means enqueue only; owner retains normal completion/error handling. */
bool lie_hip_qwen_quantize_q8_tiled(const float *input,void *output,
    size_t rows,size_t k,void *stream);
bool lie_hip_qwen_swiglu_q8_tiled(const float *gate,const float *up,void *output,
    size_t rows,size_t k,void *stream);
#ifdef __cplusplus
}
#endif
#endif
