/* SPDX-License-Identifier: MIT */
/* Private ownership fixture only; no GPU or CPU model arithmetic. */
#ifndef LIE_TEST_WRITE_NORM_CUDA_RUNTIME_API_H
#define LIE_TEST_WRITE_NORM_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3 };
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
#endif
