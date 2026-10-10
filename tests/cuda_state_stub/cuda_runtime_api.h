/* SPDX-License-Identifier: MIT */
/* Private deferred-operation CPU fixture; never a numerical provider. */
#ifndef LIE_TEST_STATE_CUDA_RUNTIME_API_H
#define LIE_TEST_STATE_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef struct test_stream *cudaStream_t;
typedef struct test_event *cudaEvent_t;
typedef int cudaError_t;
#define cudaStreamLegacy ((cudaStream_t)1)
#define cudaStreamPerThread ((cudaStream_t)2)
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorNotReady=2,cudaErrorMemoryAllocation=3,cudaStreamNonBlocking=1,cudaEventDisableTiming=2,
       cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3,cudaDevAttrIntegrated=5 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal=0,cudaStreamCaptureModeThreadLocal=1,cudaStreamCaptureModeRelaxed=2 };
cudaError_t cudaMemGetInfo(size_t *,size_t *);
cudaError_t cudaDeviceGetAttribute(int *,int,int);
cudaError_t cudaGetDevice(int *);
cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
#endif
