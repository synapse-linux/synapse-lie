/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_SAMPLING_H
#define LIE_HIP_GPU_SAMPLING_H
#include "lie/gpu_sampling.h"
#include "lie/status.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed buffers/queue, no allocation/free, no wait, no hidden RNG draw.
 * Workspace payload and host upload spans outlive all queued consumers.
 * SDK errors return their actual status; numerical launches retain upstream
 * asynchronous last-error observation by the existing caller. */
lie_status lie_hip_gpu_argmax(const float *,uint32_t *,size_t,void *,lie_error *);
lie_status lie_hip_gpu_batched_argmax(const float *,uint32_t *,size_t,size_t,
    float *,size_t,void *,lie_error *);
lie_status lie_hip_gpu_sort_logits(const float *,lie_gpu_sampling_workspace *,void *,lie_error *);
lie_status lie_hip_gpu_sampling(const float *,uint32_t *,size_t,
    const lie_gpu_sampling_parameters *,const lie_sampling_penalty *,size_t,
    lie_gpu_sampling_workspace *,void *,lie_error *);
lie_status lie_hip_gpu_speculative_sampling(const float *,uint32_t *,uint32_t *,size_t,
    const lie_gpu_sampling_parameters *,uint32_t,float,const uint32_t *,const float *,
    size_t,double,double,const lie_sampling_penalty *,size_t,
    lie_gpu_sampling_workspace *,void *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
