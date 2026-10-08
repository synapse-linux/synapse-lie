/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_GRAPH_INTERNAL_H
#define LIE_CUDA_QWEN_GRAPH_INTERNAL_H
#include "lie/cuda_qwen_graph.h"
#include "lie/cuda_embedding.h"
#include "lie/cuda_head.h"
#include "lie/cuda_ple.h"
#include "lie/cuda_linear_layer.h"
#include "lie/cuda_linear_cycle.h"
#include "lie/cuda_attn_layer.h"
typedef struct { void *base;uint64_t used,capacity;int failed; } lie_qwen_graph_arena;
typedef struct {
    const lie_qwen_model_weights *host;const lie_qwen_mlx_config *c;
    uint32_t rows,mode,capacity,context,bits,deferred,original,multi;void *stream;
    lie_kernel_setup *kernel_setup;
    lie_cuda_gdn_launch gdn_launch;lie_cuda_expert_launch expert_launch;
    lie_cuda_qwen_state_view state;
    lie_cuda_span input,output,pss,upstream,status,logits;
    lie_qwen_graph_arena arena;
} lie_qwen_graph_build;
/* One sequence per current graph/state owner. Shared row-table packing remains
 * generic; this adapter maps the model's six attention cache fields and actual
 * layer ordinals. Fixed HOST descriptors never move or allocate during steps. */
typedef struct {
    uint32_t layers;
    uint64_t ints_bytes,pointers_bytes,pointers_offset,pinned_bytes,device_bytes;
} lie_qwen_graph_table_sizes;
typedef struct {
    lie_row_tables_segment segment;
    lie_row_pointer_loan loans[LIE_QWEN_MLX_LAYERS*6];
    lie_cuda_span positions[1];
    lie_cuda_attn_multi_binding bindings[LIE_QWEN_MLX_LAYERS];
    uint32_t capacities[1];
    lie_cuda_attn_multi_storage_binding storage_bindings[LIE_QWEN_MLX_LAYERS];
    lie_row_tables_info info;
} lie_qwen_graph_tables;
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_qwen_graph_copy_validate(lie_cuda_span,lie_cuda_span,uint64_t,lie_cuda_span,void *,lie_error *);
lie_status lie_qwen_graph_copy_enqueue(lie_cuda_span,lie_cuda_span,uint64_t,lie_cuda_span,void *,lie_error *);
#ifdef __cplusplus
}
#endif
lie_cuda_span lie_qwen_graph_reserve(lie_qwen_graph_arena *,uint64_t);
lie_status lie_qwen_graph_linear(lie_qwen_graph_build *,uint32_t,const lie_cuda_qwen_layer_weights *,lie_cuda_linear_layer_args *,lie_error *);
lie_status lie_qwen_graph_linear_cycle(lie_qwen_graph_build *,uint32_t,const lie_cuda_qwen_layer_weights *,const lie_cuda_gdn_round_args *,lie_cuda_linear_cycle_args *,lie_error *);
lie_status lie_qwen_graph_attention(lie_qwen_graph_build *,uint32_t,const lie_cuda_qwen_layer_weights *,lie_cuda_attn_layer_args *,lie_error *);
lie_status lie_qwen_graph_ple(lie_qwen_graph_build *,uint32_t,const lie_cuda_qwen_ple_weights *,lie_cuda_ple_args *,lie_cuda_span *,lie_affine4_layout *,lie_error *);
lie_status lie_qwen_graph_head(lie_qwen_graph_build *,const lie_cuda_qwen_global_weights *,lie_cuda_head_args *,lie_error *);
lie_status lie_qwen_graph_tables_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_graph_options *,lie_qwen_graph_table_sizes *,lie_error *);
lie_status lie_qwen_graph_tables_storage_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_graph_options *,lie_qwen_graph_table_sizes *,lie_error *);
lie_status lie_qwen_graph_tables_prepare(const lie_qwen_mlx_config *,const lie_cuda_qwen_graph_options *,
    const lie_cuda_qwen_state_view *,uint32_t position,uint32_t rows,const lie_qwen_graph_table_sizes *,
    void *pinned,lie_cuda_span device_ints,lie_cuda_span device_pointers,lie_qwen_graph_tables *,lie_error *);
lie_status lie_qwen_graph_tables_storage_prepare(const lie_qwen_mlx_config *,const lie_cuda_qwen_graph_options *,uint32_t cache_capacity,
    const lie_cuda_qwen_state_view *,uint32_t position,uint32_t rows,const lie_qwen_graph_table_sizes *,
    void *pinned,lie_cuda_span device_ints,lie_cuda_span device_pointers,lie_qwen_graph_tables *,lie_error *);
#endif
