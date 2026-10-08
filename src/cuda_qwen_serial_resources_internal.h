/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_RESOURCES_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_RESOURCES_INTERNAL_H
#include "lie/cuda_qwen_serial_resources.h"
#include <pthread.h>
struct lie_cuda_qwen_serial_resources {
    pthread_t owner;
    int device;
    lie_cuda_qwen_weights *weights;
    lie_cuda_memory *memory;
    void *stream;
    /* Numerical enqueue override only while an exclusive graph records.
     * The immutable resource/memory/completion queue remains stream. */
    void *capture_stream;
    lie_cuda_qwen_serial_resource_layout layout;
    lie_cuda_qwen_slots *state;
    lie_cuda_qwen_slots_view state_view;
    lie_cuda_qwen_buffers_group *buffers;
    lie_cuda_qwen_buffers_view buffer_views[LIE_QWB_GROUP_COUNT];
    struct lie_cuda_qwen_serial_resources *parent,*children,*next,*active;
    uint64_t generation,reserved_device,reserved_pinned,reserved_metadata;
    uint32_t weight_pinned,memory_pinned,state_held,buffer_held[LIE_QWB_GROUP_COUNT];
    uint32_t failed,closing,child_count,attached;
    uint32_t chain_rows[LIE_QWEN_MLX_LAYERS];
    uint64_t chain_submissions,replay_submissions;
};
lie_status lie_qwen_serial_resource_active(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_ticket,lie_error *);
int lie_qwen_serial_resource_destination(lie_cuda_qwen_serial_resources *,const void *,size_t,size_t);
#endif
