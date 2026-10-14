/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MEMORY_INTERNAL_H
#define LIE_CUDA_MEMORY_INTERNAL_H
#include "lie/cuda_memory.h"
#include <pthread.h>
#include <stdatomic.h>
/* C17 wrapper owns reusable CUDA event handles as opaque pointers. */
typedef struct {void *event;uint32_t next,borrowed,recorded;} lie_cuda_memory_event;
struct lie_cuda_memory {
    pthread_t owner;int device;void *stream;lie_cache_pool *pool;
    lie_kernel_setup *kernel_setup;
    uint64_t metadata_bytes;uint32_t pins;atomic_uint failed;
    void *upload;atomic_uint upload_pins;
    void *capture;uint32_t capture_active,graph_contexts;
    lie_cuda_memory_event *events;uint32_t max_events,free_event;
};
#endif
