/* SPDX-License-Identifier: MIT */
/* Compile-only device identity declarations for the CPU lifecycle fixture. */
#ifndef LIE_TEST_EXECUTOR_CUDA_RUNTIME_API_H
#define LIE_TEST_EXECUTOR_CUDA_RUNTIME_API_H
typedef int cudaError_t;
enum { cudaSuccess=0 };
struct cudaDeviceProp { struct { char bytes[16]; } uuid; int major,minor; };
cudaError_t cudaGetDevice(int *);
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *,int);
cudaError_t cudaRuntimeGetVersion(int *);
cudaError_t cudaDriverGetVersion(int *);
#endif
