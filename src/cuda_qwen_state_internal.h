/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_STATE_INTERNAL_H
#define LIE_CUDA_QWEN_STATE_INTERNAL_H
#include "lie/cuda_qwen_state.h"
#include "lie/cache_pool.h"
#include <pthread.h>
typedef struct { uint64_t offset,bytes; } lie_qwen_region;
typedef struct { lie_qwen_region recurrent[2],convolution[2],k,v,k_scales,v_scales,index_keys,pooled; } lie_qwen_state_layer_layout;
typedef struct {
    lie_cuda_qwen_state_sizes sizes;
    uint32_t cache_capacity;
    lie_qwen_region position,ids,rope;
    lie_qwen_state_layer_layout layer[LIE_QWEN_MLX_LAYERS];
    lie_qwen_region tail[LIE_QWEN_MLX_PLE_LAYERS][2];
} lie_qwen_state_layout;
typedef struct lie_qwen_state_cycle lie_qwen_state_cycle;
struct lie_cuda_qwen_state {
    lie_qwen_mlx_config config;lie_cuda_qwen_state_options options;
    lie_qwen_state_layout layout;lie_cuda_qwen_state_status status;
    pthread_t owner;int device;void *stream,*event;
    void *arena;uint32_t *host;
    lie_cuda_qwen_layer_state layer[LIE_QWEN_MLX_LAYERS];
    lie_cuda_qwen_layer_state auxiliary_cache;
    lie_cuda_qwen_ple_state ple[LIE_QWEN_MLX_PLE_LAYERS];
    int32_t history[LIE_QWEN_NGRAM_MAX-1],candidate_history[LIE_QWEN_NGRAM_MAX-1];
    lie_qwen_state_cycle *cycle;
    lie_cache_pool *cache_pool;lie_cache_storage *cache_owner;uint32_t dynamic_cache;
    lie_cuda_memory *memory;
};
lie_status lie_cuda_qwen_state_layout(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,lie_qwen_state_layout *,lie_error *);
lie_status lie_cuda_qwen_state_layout_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,lie_qwen_state_layout *,lie_error *);
lie_status lie_cuda_qwen_state_layout_dynamic(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,lie_qwen_state_layout *,lie_error *);
lie_status lie_qwen_cache_geometry(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,
    lie_cache_storage_options *,lie_cache_plane [6],lie_cache_pool_options *,uint64_t *,lie_error *);
#endif
