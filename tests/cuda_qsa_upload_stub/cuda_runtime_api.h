/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_QSA_UPLOAD_CUDA_RUNTIME_API_H
#define LIE_TEST_QSA_UPLOAD_CUDA_RUNTIME_API_H
#include <stddef.h>
#define CUDART_VERSION 12000
typedef void *cudaStream_t;
typedef int cudaError_t;
enum cudaMemoryType { cudaMemoryTypeHost=1,cudaMemoryTypeDevice=2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice=1 };
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaErrorInvalidValue=2 };
struct cudaPointerAttributes { enum cudaMemoryType type; };
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *,const void *);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,enum cudaMemcpyKind,cudaStream_t);
const char *cudaGetErrorString(cudaError_t);
#endif
