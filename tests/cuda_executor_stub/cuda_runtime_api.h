/* SPDX-License-Identifier: MIT */
/* Compile-only device identity declarations for the CPU lifecycle fixture. */
#ifndef LIE_TEST_EXECUTOR_CUDA_RUNTIME_API_H
#define LIE_TEST_EXECUTOR_CUDA_RUNTIME_API_H
#include "../cuda_collective_stub/cuda_runtime_api.h"
enum { cudaHostAllocPortable=1 };
struct cudaDeviceProp { struct { char bytes[16]; } uuid; int major,minor,multiProcessorCount; };
cudaError_t cudaHostAlloc(void **,size_t,unsigned);
cudaError_t cudaMemcpy(void *,const void *,size_t,int);
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *,int);
cudaError_t cudaRuntimeGetVersion(int *);
cudaError_t cudaDriverGetVersion(int *);
#endif
