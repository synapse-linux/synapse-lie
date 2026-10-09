/* SPDX-License-Identifier: MIT */
/* Metadata-only endpoints for the collective owner test. */
#ifndef LIE_TEST_COLLECTIVE_CUDA_RUNTIME_API_H
#define LIE_TEST_COLLECTIVE_CUDA_RUNTIME_API_H
#include "../cuda_buffers_stub/cuda_runtime_api.h"
enum cudaStreamCaptureMode { cudaStreamCaptureModeRelaxed=0 };
enum {cudaDevAttrComputeCapabilityMajor=100,cudaDevAttrComputeCapabilityMinor=101,
      cudaDevAttrMultiProcessorCount=102,cudaDevAttrMaxThreadsPerMultiProcessor=103,
      cudaDevAttrMaxRegistersPerMultiprocessor=104,cudaDevAttrMaxBlocksPerMultiprocessor=105};
cudaError_t cudaDeviceGetAttribute(int *,int,int);
cudaError_t cudaMemGetInfo(size_t *,size_t *);
cudaError_t cudaMemcpy2DAsync(void *,size_t,const void *,size_t,size_t,size_t,int,cudaStream_t);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaEventSynchronize(cudaEvent_t);
#endif
