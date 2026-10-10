/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_TEXT_LOAD_H
#define LIE_CUDA_MODELOPT_TEXT_LOAD_H
#include "lie/cuda_qwen_weight_prepare.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_TEXT_LOAD_ABI 1u
typedef enum {
    LIE_MODELOPT_LOAD_LAYER_BEFORE=1,
    LIE_MODELOPT_LOAD_LAYER_AFTER=2,
    LIE_MODELOPT_LOAD_PLE_MAP=3,
    LIE_MODELOPT_LOAD_PLE_START=4,
    LIE_MODELOPT_LOAD_DRAFT=5
} lie_cuda_modelopt_load_phase;
/* Caller-owned read-ahead, table and optional draft hooks. LAYER_BEFORE queues
 * current/next source groups under the original two-layer window;
 * LAYER_AFTER records/drops/releases the completed group's unused sources.
 * PLE_MAP maps table shards
 * after checked GPU hash vectors; PLE_START submits prefetch after both
 * optional scales and before convolution/projections. DRAFT runs after the
 * complete head and before global RoPE. A configured PLE requires a hook;
 * the separate MTP/vision model owners are outside this text load. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    lie_status (*before)(void *,lie_cuda_modelopt_load_phase,uint32_t,lie_error *);
} lie_cuda_modelopt_load_control;
/* Caller owns arrays and all resident GPU allocations through a separate
 * persistent store. This object receives no HTTP or benchmark state. Failure
 * leaves every already-published span retained for that store's checked close.
 * submitted means source calls completed, not GPU completion or serving. */
typedef struct {
    uint32_t abi_version,struct_bytes,layer_capacity,ple_capacity;
    lie_cuda_qwen_modelopt_layer_weights *layer;
    lie_cuda_qwen_modelopt_ple_weights *ple;
    float *ple_scale,*ple_scale_2;
    lie_qwen_norm_convention norm;
    lie_cuda_qwen_modelopt_embedding_weights embedding;
    lie_cuda_qwen_modelopt_tail_weights tail;
    lie_cuda_span inv_freq;
    uint32_t loaded_layers,loaded_ple,submitted,failed;
} lie_cuda_modelopt_text_weights;
/* Exact single-rank ModelOpt text weights.load ordering on the supplied
 * creator-owned source/preparation scope. Caller must install a persistent
 * resident allocator before this call, own mapped PLE tables independently,
 * and keep the catalogue alive through checked scope closure. */
lie_status lie_cuda_modelopt_text_load(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_text_weights *,lie_cuda_modelopt_text_weights *,
    const lie_cuda_modelopt_load_control *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
