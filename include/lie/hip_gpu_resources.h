/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_RESOURCES_H
#define LIE_HIP_GPU_RESOURCES_H
#include "lie/gpu_resources.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_hip_gpu_resources_open(uint32_t device, void *stream,
    lie_gpu_resources **out, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
