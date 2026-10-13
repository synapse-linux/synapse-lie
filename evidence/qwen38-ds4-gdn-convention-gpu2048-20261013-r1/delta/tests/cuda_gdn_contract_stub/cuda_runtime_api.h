/* SPDX-License-Identifier: MIT */
/* Host contract fixture only. No CUDA calls execute successfully. */
#ifndef LIE_GDN_CONTRACT_STUB_H
#define LIE_GDN_CONTRACT_STUB_H
#include <stddef.h>
typedef int cudaError_t;
typedef void *cudaStream_t;
enum {cudaSuccess=0,cudaErrorUnknown=1,cudaMemcpyDeviceToDevice=3};
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
#endif
