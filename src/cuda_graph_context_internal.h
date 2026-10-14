/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GRAPH_CONTEXT_INTERNAL_H
#define LIE_CUDA_GRAPH_CONTEXT_INTERNAL_H
#include "lie/cuda_graph_context.h"
struct lie_cuda_graph_context {
    lie_cuda_memory *memory;lie_cache_pool_private_ticket pool;
    lie_cuda_graph_capture *active;
    void *active_stream;
    uint32_t pinned,registered,failed,references;
    uint64_t barriers,captures,replays;
};
#endif
