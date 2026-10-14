/* SPDX-License-Identifier: MIT */
/* Private host-only fault fixture; not a CUDA implementation. */
#ifndef LIE_HC_RETYPE_CUDA_STUB_H
#define LIE_HC_RETYPE_CUDA_STUB_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef int cudaError_t;
enum {cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2};
cudaError_t cudaMemcpy(void *,const void *,size_t,int);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
const char *cudaGetErrorString(cudaError_t);
#endif
