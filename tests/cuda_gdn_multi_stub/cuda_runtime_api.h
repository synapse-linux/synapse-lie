/* SPDX-License-Identifier: MIT */
/* Private parser/metadata fixture only; every CUDA call refuses. */
#ifndef LIE_TEST_GDN_MULTI_CUDA_RUNTIME_API_H
#define LIE_TEST_GDN_MULTI_CUDA_RUNTIME_API_H
#include <stddef.h>
typedef int cudaError_t;
typedef void *cudaStream_t;
typedef void *cudaGraph_t;
typedef void *cudaGraphExec_t;
enum { cudaSuccess=0,cudaErrorUnknown=1,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,
       cudaStreamNonBlocking=1,cudaStreamCaptureModeGlobal=0 };
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMalloc(void **,size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpy(void *,const void *,size_t,int);
cudaError_t cudaMemcpyAsync(void *,const void *,size_t,int,cudaStream_t);
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *,unsigned);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamBeginCapture(cudaStream_t,int);
cudaError_t cudaStreamEndCapture(cudaStream_t,cudaGraph_t *);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *,cudaGraph_t,unsigned long long);
cudaError_t cudaGraphLaunch(cudaGraphExec_t,cudaStream_t);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);
#endif
