/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SLOTS_INTERNAL_H
#define LIE_CUDA_QWEN_SLOTS_INTERNAL_H
#include "lie/cuda_qwen_slots.h"
#include <pthread.h>
typedef struct {
    lie_cache_storage *base,*head;
    uint32_t cur[LIE_QWEN_MLX_LAYERS];
    int64_t history[32];
} lie_qwen_owned_slot;
struct lie_cuda_qwen_slots {
    pthread_t owner;int device;
    lie_cuda_memory *memory;void *stream;
    lie_cuda_qwen_slots_layout layout;
    lie_qwen_owned_slot *states;
    lie_cuda_qwen_slot_view *views;
    lie_cuda_qwen_buffers_group *buffers;
    lie_cuda_qwen_gdn *gdn;
    lie_cuda_qwen_buffers_view buffer_views[LIE_QWB_GROUP_COUNT];
    lie_cuda_qwen_gdn_view gdn_view;
    uint32_t memory_pinned,buffer_held[LIE_QWB_GROUP_COUNT],gdn_held;
    uint32_t holds,failed,closing,drained,constructed_slots;
};
#endif
