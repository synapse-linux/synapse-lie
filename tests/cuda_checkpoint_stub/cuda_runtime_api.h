/* SPDX-License-Identifier: MIT */
/* Deferred CPU copies for the checkpoint contract fixture. */
#ifndef LIE_TEST_CHECKPOINT_CUDA_RUNTIME_API_H
#define LIE_TEST_CHECKPOINT_CUDA_RUNTIME_API_H
#include "../cuda_state_stub/cuda_runtime_api.h"
#define CUDART_VERSION LIE_TEST_CUDART_VERSION
struct cudaDeviceProp { int major, minor; };
struct cudaMemcpyAttributes { int srcAccessOrder; };
enum { cudaMemcpySrcAccessOrderStream = 1 };
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *, int);
cudaError_t cudaMemcpyBatchAsync(void *const *, const void *const *, const size_t *,
    size_t, struct cudaMemcpyAttributes *, size_t *, size_t, cudaStream_t);
#endif
