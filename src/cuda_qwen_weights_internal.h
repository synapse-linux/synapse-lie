/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WEIGHTS_INTERNAL_H
#define LIE_CUDA_QWEN_WEIGHTS_INTERNAL_H
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_qwen_weight_loading.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
struct lie_cuda_qwen_weights {
    const lie_qwen_model_weights *host;const lie_qwen_mlx_config *config;
    lie_qwen_norm_convention norm;lie_cuda_qwen_weight_options options;lie_cuda_qwen_weight_state state;
    pthread_t owner;int device;cudaStream_t stream;
    lie_cuda_span groups[2+LIE_QWEN_MLX_LAYERS+LIE_QWEN_MLX_PLE_LAYERS];
    unsigned ready[2+LIE_QWEN_MLX_LAYERS+LIE_QWEN_MLX_PLE_LAYERS];
    uint32_t mtp_group;
    lie_cuda_span temporary;
    lie_cuda_qwen_global_weights global;lie_cuda_qwen_layer_weights layer[LIE_QWEN_MLX_LAYERS];
    lie_cuda_qwen_ple_weights ple[LIE_QWEN_MLX_PLE_LAYERS];
    lie_cuda_qwen_mtp_weights mtp;lie_cuda_qwen_draft_weights draft;
    unsigned char *staging;size_t staging_bytes,cursor;uint32_t current,loading;
    lie_cuda_memory *memory;
    lie_direct_reader *reader;cudaEvent_t read_events[2];uint32_t read_recorded[2];
    lie_qwen_model_weights *native_host;
    void *native;lie_status (*native_close)(struct lie_cuda_qwen_weights *,lie_error *);
    void *touch_context;lie_status (*touch)(void *,const lie_weight_file *,lie_error *);
    lie_cuda_qwen_weight_loading_state native_state;
    lie_cuda_span *native_arrays;
    uint32_t native_array_count,native_array_capacity;
};
/* Private C17 resident-store integration. These are never model numerical
 * work, never HTTP policy, and introduce no worker or payload staging. */
lie_status qww_create_native(lie_qwen_model_weights *,const lie_cuda_qwen_weight_options *,lie_cuda_memory *,lie_cuda_qwen_weights **,lie_error *);
lie_status qww_check(const lie_cuda_qwen_weights *,uint32_t allow_failed,lie_error *);
lie_status qww_reserve(lie_cuda_qwen_weights *,size_t,lie_cuda_span *,lie_error *);
lie_status qww_reader_open(lie_cuda_qwen_weights *,uint64_t,lie_error *);
lie_status qww_reader_close(lie_cuda_qwen_weights *,lie_error *);
lie_status qww_embedding(lie_cuda_qwen_weights *,lie_error *);
uint32_t qww_array_capacity(const lie_qwen_mlx_config *,uint32_t has_draft);
lie_status qww_array_allocate(void *,uint64_t,lie_cuda_span *,lie_error *);
lie_status qww_array_take(void *,lie_cuda_weight_tensor **,lie_cuda_span *,lie_error *);
lie_status qww_array_adopt(void *,lie_cuda_span *,lie_error *);
#endif
