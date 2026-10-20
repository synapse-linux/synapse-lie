/* SPDX-License-Identifier: MIT */
/* Private fault-injection fixture. Never used by production/CUDA builds. */
#ifndef LIE_TEST_CUDA_RUNTIME_API_H
#define LIE_TEST_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef struct test_cuda_stream *cudaStream_t;
typedef struct test_cuda_event *cudaEvent_t;
typedef int cudaError_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal,cudaStreamCaptureModeThreadLocal,cudaStreamCaptureModeRelaxed };
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorMemoryAllocation=3,cudaErrorNotReady=34,cudaStreamNonBlocking=1,cudaMemcpyHostToDevice=1,cudaEventDisableTiming=2 };
cudaError_t cudaGetLastError(void);
cudaError_t cudaGetDevice(int *);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
#endif
