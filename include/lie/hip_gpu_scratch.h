/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_SCRATCH_H
#define LIE_HIP_GPU_SCRATCH_H
#include "lie/gpu_scratch.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed HIP stream, original 256MiB/256-byte stack policy, no eager arena. */
lie_status lie_hip_gpu_scratch_open(uint32_t device, void *stream,
    lie_gpu_scratch **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
