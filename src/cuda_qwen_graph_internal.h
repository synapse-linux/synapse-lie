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
    uint32_t rows,mode,capacity,context,bits,deferred,original;void *stream;
    lie_cuda_gdn_launch gdn_launch;lie_cuda_expert_launch expert_launch;
    lie_cuda_qwen_state_view state;
    lie_cuda_span input,output,pss,upstream,status,logits;
    lie_qwen_graph_arena arena;
} lie_qwen_graph_build;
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
#endif
