/* SPDX-License-Identifier: MIT */
/* CPU lifecycle simulator only; no CUDA runtime or model arithmetic. */
#ifndef LIE_TEST_GDN_CYCLE_RUNTIME_H
#define LIE_TEST_GDN_CYCLE_RUNTIME_H
#include <stddef.h>
typedef int cudaError_t;
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
#define cudaStreamLegacy ((cudaStream_t)1)
#define cudaStreamPerThread ((cudaStream_t)2)
enum {cudaSuccess=0,cudaErrorUnknown=1,cudaErrorNotReady=2,cudaEventDisableTiming=2,
      cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2};
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaGetDevice(int *);
cudaError_t cudaMallocHost(void **,size_t);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *,unsigned);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
#endif
