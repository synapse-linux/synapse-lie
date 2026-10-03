/* SPDX-License-Identifier: MIT */
/* Private graph-ownership fixture. No GPU or numerical CPU implementation. */
#ifndef LIE_TEST_GRAPH_CUDA_RUNTIME_API_H
#define LIE_TEST_GRAPH_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef void *cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaMemcpyHostToDevice=1 };
cudaError_t cudaGetDevice(int *);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
#endif
