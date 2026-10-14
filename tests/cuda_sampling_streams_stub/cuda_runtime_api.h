/* SPDX-License-Identifier: MIT */
/* Inert HOST endpoint ABI only; no CUDA/device or neural arithmetic. */
#ifndef LIE_TEST_SAMPLING_STREAMS_CUDA_RUNTIME_API_H
#define LIE_TEST_SAMPLING_STREAMS_CUDA_RUNTIME_API_H
#include "../cuda_collective_stub/cuda_runtime_api.h"
typedef void (*cudaHostFn_t)(void *);
cudaError_t cudaLaunchHostFunc(cudaStream_t,cudaHostFn_t,void *);
#endif
