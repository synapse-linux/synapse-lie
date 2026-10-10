/* SPDX-License-Identifier: MIT */
/* Private graph-ownership fixture. No GPU or numerical CPU implementation. */
#ifndef LIE_TEST_GRAPH_CUDA_RUNTIME_API_H
#define LIE_TEST_GRAPH_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
typedef int cudaError_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeRelaxed=0 };
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorMemoryAllocation=3,cudaErrorNotReady=4,cudaEventDisableTiming=2,cudaMemcpyHostToDevice=1,cudaStreamNonBlocking=1,cudaDevAttrComputeCapabilityMajor=2,cudaDevAttrComputeCapabilityMinor=3,cudaDevAttrMultiProcessorCount=4,cudaDevAttrMaxThreadsPerMultiProcessor=5 };
cudaError_t cudaGetLastError(void);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaGetDevice(int *);
cudaError_t cudaDeviceGetAttribute(int *,int,int);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
#endif
