/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ACTIVATIONS_H
#define LIE_HIP_QWEN_ACTIVATIONS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans and HIP stream. No allocation, CPU conversion,
 * synchronization or alternate numerical policy. true means enqueue only;
 * callers retain completion/error checks and buffer lifetimes. Positive counts
 * must fit their spans and the original unsigned launch grid. Widening alone
 * retains count==0 no-op; other zero counts and invalid host bindings return
 * false before enqueue. Narrow storage is GGUF F16 (1) or BF16 (30). */
bool lie_hip_qwen_narrow(const float *input,void *output,uint32_t storage_type,
    size_t count,void *stream);
bool lie_hip_qwen_widen_half(const void *input,float *output,size_t count,void *stream);
/* x <- SiLU(x * scale), preserving the original placement of the scale. */
bool lie_hip_qwen_silu_scale(float *x,float scale,size_t count,void *stream);
bool lie_hip_qwen_swiglu(float *gate,const float *up,size_t count,void *stream);
bool lie_hip_qwen_swiglu_half(const float *gate,const float *up,void *output,
    size_t count,void *stream);
bool lie_hip_qwen_sigmoid_mul(float *x,const float *gate,size_t count,void *stream);
#ifdef __cplusplus
}
#endif
#endif
