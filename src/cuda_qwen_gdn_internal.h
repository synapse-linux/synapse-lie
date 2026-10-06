/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_GDN_INTERNAL_H
#define LIE_CUDA_QWEN_GDN_INTERNAL_H
#include "lie/cuda_qwen_gdn.h"
#include <pthread.h>
typedef struct { void *data;uint64_t bytes,logical,retired;uint32_t active; } lie_gdn_pinned_block;
struct lie_cuda_qwen_gdn {
    pthread_t owner;int device;uint32_t holds,failed,closing,drained,memory_pinned,group_held;
    lie_cuda_memory *memory;lie_cuda_qwen_buffers_group *group;lie_cuda_qwen_buffers_view window;
    lie_cuda_qwen_gdn_sizes sizes;lie_cuda_gdn_cycle_fields fields;
    lie_pending_rows *core;lie_cuda_gdn_cycle *cycle;void *stream;
    /* Default upstream power-of-two bins, at most two live table sources.
     * Completed HOST loans cache LIFO; no stream event/worker is added. */
    lie_gdn_pinned_block pinned[128];uint64_t pinned_serial,pinned_cached_bytes;
};
#endif
