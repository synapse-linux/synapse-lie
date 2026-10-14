/* SPDX-License-Identifier: MIT */
/* Inert CUDA ABI declarations for HOST control/retirement fixtures only. */
#ifndef LIE_TEST_NUCLEUS_FLOW_CUDA_RUNTIME_API_H
#define LIE_TEST_NUCLEUS_FLOW_CUDA_RUNTIME_API_H
#include "../cuda_buffers_stub/cuda_runtime_api.h"
typedef void (*cudaHostFn_t)(void *);
cudaError_t cudaLaunchHostFunc(cudaStream_t,cudaHostFn_t,void *);
#endif
