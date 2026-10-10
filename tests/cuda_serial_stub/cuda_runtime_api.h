/* SPDX-License-Identifier: MIT */
/* Private HOST controller fixture, never CUDA or model arithmetic. */
#ifndef LIE_TEST_SERIAL_CUDA_RUNTIME_API_H
#define LIE_TEST_SERIAL_CUDA_RUNTIME_API_H
#include "../cuda_collective_stub/cuda_runtime_api.h"
typedef void *cudaGraph_t;
typedef void *cudaGraphExec_t;
typedef enum cudaStreamCaptureStatus {cudaStreamCaptureStatusNone,cudaStreamCaptureStatusActive,cudaStreamCaptureStatusInvalidated} cudaStreamCaptureStatus;
enum {cudaStreamCaptureModeThreadLocal=1};
enum {cudaGraphInstantiateFlagAutoFreeOnLaunch=1,cudaGraphInstantiateFlagUseNodePriority=2};
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaStreamBeginCapture(cudaStream_t,int);
cudaError_t cudaStreamEndCapture(cudaStream_t,cudaGraph_t *);
cudaError_t cudaStreamIsCapturing(cudaStream_t,cudaStreamCaptureStatus *);
cudaError_t cudaGraphLaunch(cudaGraphExec_t,cudaStream_t);
cudaError_t cudaGraphGetNodes(cudaGraph_t,void **,size_t *);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *,cudaGraph_t,unsigned long long);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);
#endif
