/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MLX_H
#define LIE_QWEN_MLX_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_MLX_LAYERS 128u
#define LIE_QWEN_MLX_PLE_LAYERS 16u
#define LIE_QWEN_MLX_STOP_IDS 16u
typedef enum { LIE_QWEN_LINEAR=1,LIE_QWEN_ATTENTION=2 } lie_qwen_layer_kind;
typedef enum { LIE_QWEN_QUANT_MLX=0,LIE_QWEN_QUANT_MODELOPT=1 } lie_qwen_quant_kind;
/* Model facts only, not provider capability flags or GPU memory-fit promises. */
typedef struct {
    uint32_t hidden,layers,vocab,context,heads,kv_heads,head_dim,rotary_dim;
    uint32_t layer_types[LIE_QWEN_MLX_LAYERS],mrope_sections[3],mrope_interleaved;
    double rms_epsilon,rope_theta,rotary_factor;
    uint32_t key_heads,value_heads,key_dim,value_dim,conv_kernel;
    uint32_t experts,top_k,moe_width,shared_width,hc_streams,hc_lowrank;
    uint32_t index_heads,index_kv_heads,index_dim,index_budget,index_ratio;
    uint32_t ple_count,ple_layers[LIE_QWEN_MLX_PLE_LAYERS],ple_dim,ple_kernel;
    uint32_t ngram_size,ngram_heads,ngram_vocab_base,ngram_divisor,ngram_shards,ngram_seed,ple_eos;
    uint32_t eos_count,eos[LIE_QWEN_MLX_STOP_IDS],bits,group_size;
    uint32_t mtp_layers;double mtp_rope_theta;
    uint32_t has_vision,vision_depth,vision_hidden,vision_heads,vision_width,vision_positions;
    uint32_t vision_channels,vision_patch,vision_temporal_patch,vision_merge;
    uint32_t image_token,video_token,vision_start,vision_end;
    /* Zero quant_kind preserves existing MLX fixtures. ModelOpt metadata may
     * be parsed before its weight/forward executor is admitted. */
    uint32_t quant_kind,nvfp4_group;
} lie_qwen_mlx_config;
/* Locale-neutral, bounded config JSON. Generation JSON may be omitted only if
 * the configuration supplies stop IDs; supplied generation IDs are merged.
 * On failure the caller's output is unchanged. No payload or GPU access. */
lie_status lie_qwen_mlx_config_parse(const void *,size_t,const void *,size_t,
                                    lie_qwen_mlx_config *,lie_error *);
/* Read config.json and generation_config.json from the index's pinned root. */
lie_status lie_qwen_mlx_config_load(const lie_weight_index *,lie_qwen_mlx_config *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
