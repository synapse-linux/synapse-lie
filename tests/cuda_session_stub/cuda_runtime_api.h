/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_SESSION_CUDA_RUNTIME_API_H
#define LIE_TEST_SESSION_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
typedef int cudaError_t;
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorNotReady=2,cudaErrorMemoryAllocation=3,cudaStreamNonBlocking=1,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaDevAttrIntegrated=5,cudaEventDisableTiming=6,cudaHostAllocPortable=1 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeRelaxed=0 };
cudaError_t cudaMemGetInfo(size_t *,size_t *);
cudaError_t cudaDeviceGetAttribute(int *,int,int);
cudaError_t cudaGetLastError(void);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaGetDevice(int *);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaHostAlloc(void **,size_t,unsigned);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemcpy(void *,const void *,size_t,int);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
#endif
