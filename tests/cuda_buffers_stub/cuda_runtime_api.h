/* SPDX-License-Identifier: MIT */
/* HOST metadata endpoint; not a CUDA implementation or numerical forward. */
#ifndef LIE_TEST_BUFFERS_CUDA_RUNTIME_API_H
#define LIE_TEST_BUFFERS_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
typedef int cudaError_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeRelaxed=0 };
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorMemoryAllocation=3,cudaErrorNotReady=4,cudaStreamNonBlocking=1,cudaEventDisableTiming=2,
       cudaMemcpyHostToDevice=5,cudaMemcpyDeviceToHost=6,cudaMemcpyDeviceToDevice=7 };
#define cudaStreamLegacy ((cudaStream_t)1)
#define cudaStreamPerThread ((cudaStream_t)2)
cudaError_t cudaGetDevice(int *);
cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
#endif
