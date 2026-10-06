/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_BUFFERS_INTERNAL_H
#define LIE_CUDA_QWEN_BUFFERS_INTERNAL_H
#include "lie/cuda_qwen_buffers.h"
#include <pthread.h>
struct lie_cuda_qwen_buffers {
    pthread_t owner;int device;
    lie_cuda_memory *memory;void *stream,*staged_event;
    lie_cuda_qwen_buffers_layout layout;
    lie_cuda_span tensors[LIE_QWB_COUNT];
    uint32_t memory_pinned,holds,failed,closing,drained;
};
struct lie_cuda_qwen_buffers_group {
    pthread_t owner;int device;
    lie_cuda_qwen_buffers *roles[LIE_QWB_GROUP_COUNT];void *stream;
    uint32_t failed,closing,drained;
};
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen_buffer_windows_enqueue(lie_cuda_span,uint32_t rows,uint32_t taps,void *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
