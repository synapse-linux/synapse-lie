/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MEMORY_INTERNAL_H
#define LIE_CUDA_MEMORY_INTERNAL_H
#include "lie/cuda_memory.h"
#include <pthread.h>
struct lie_cuda_memory {
    pthread_t owner;int device;void *stream;lie_cache_pool *pool;
    uint64_t metadata_bytes;uint32_t pins,failed;
};
#endif
