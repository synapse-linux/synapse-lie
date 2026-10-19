/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_GRAPHS_H
#define LIE_HIP_GPU_GRAPHS_H
#include "lie/gpu_graphs.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrow the Executor stream. Thread-local capture and original default
 * instantiation flags are fixed backend operations, not model policy. */
lie_status lie_hip_gpu_graphs_open(uint32_t device, void *stream,
    lie_gpu_graphs **out, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
