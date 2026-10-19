/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_VISION_KERNELS_H
#define LIE_HIP_QWEN_VISION_KERNELS_H
#include "lie/qwen_vision_launch.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans/stream; narrow storage is BF16. true means enqueue
 * only. No allocation, CPU numerical fallback, last-error query or queue wait.
 * Caller owns span extents/completion, as with the original encoder launches. */
bool lie_hip_qwen_vision_patchify(const uint8_t *,void *,uint32_t width,
    uint32_t grid_width,uint32_t count,void *stream);
bool lie_hip_qwen_vision_patch_position(float *,const float *bias,const float *positions,
    uint32_t grid_height,uint32_t grid_width,uint32_t count,void *stream);
bool lie_hip_qwen_vision_layer_norm(const float *,void *,const float *weight,
    const float *bias,uint32_t rows,uint32_t width,void *stream);
bool lie_hip_qwen_vision_bias_residual(float *,const float *,const float *bias,
    uint32_t size,uint32_t width,void *stream);
bool lie_hip_qwen_vision_activate(const float *,const float *bias,void *,
    uint32_t size,uint32_t width,bool approximate,void *stream);
bool lie_hip_qwen_vision_qkv_rope(const float *,const float *bias,void *q,void *k,void *v,
    uint32_t count,uint32_t grid_width,void *stream);
bool lie_hip_qwen_vision_softmax(const float *,void *,uint32_t length,uint32_t rows,void *stream);
bool lie_hip_qwen_vision_attention_rows(const float *,void *,uint32_t begin,uint32_t rows,void *stream);
bool lie_hip_qwen_vision_finish(float *,const float *bias,uint32_t size,uint32_t width,void *stream);
#ifdef __cplusplus
}
#endif
#endif
