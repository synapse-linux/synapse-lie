/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MODELOPT_TEXT_WEIGHTS_H
#define LIE_QWEN_MODELOPT_TEXT_WEIGHTS_H
#include "lie/qwen_modelopt_moe_weights.h"
#include "lie/qwen_ngram.h"
#include "lie/qwen_ple_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lie_qwen_modelopt_text_weights lie_qwen_modelopt_text_weights;
typedef struct {
    lie_weight_component down,inject,up,norm;
    uint32_t has_inject;
} lie_qwen_modelopt_hc_view;
typedef struct {
    lie_qwen_dense_face input,output;
    /* DeltaNet: conv,A_log,dt_bias,norm. Attention: q,k,iq,ik norms. */
    lie_weight_component parameter[4];
} lie_qwen_modelopt_branch_view;
typedef struct {
    lie_qwen_modelopt_hc_view hc[2];
    lie_qwen_modelopt_branch_view branch;
    const lie_qwen_modelopt_moe_weights *moe;
    uint32_t kind,ple_ordinal; /* UINT32_MAX means no attached PLE. */
} lie_qwen_modelopt_layer_view;
typedef struct {
    lie_weight_component key,value,parameter[4],constant[3];
    /* One source per physical n-gram shard. Optional scale/bias sources have
     * info==NULL when this table encoding has no such component. */
    const lie_weight_component *table,*scale,*bias;
    lie_weight_component table_scale,table_scale_2;
    const lie_qwen_ngram *ngram;
    uint32_t shards,kind;
    uint64_t rows;
} lie_qwen_modelopt_ple_view;
typedef struct {
    lie_weight_component embedding;
    lie_qwen_dense_weight head;
    lie_qwen_modelopt_hc_view mixer;
    uint32_t head_block_fp8;
} lie_qwen_modelopt_global_view;

/* Complete single-rank text-backbone checkpoint catalogue through the
 * original ModelOpt branch of weights.load, excluding separately owned MTP
 * and vision modules. Metadata only: no tensor payload, GPU or forward.
 * Borrowed views and index must outlive every loader; close before index. */
lie_status lie_qwen_modelopt_text_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,
                                                lie_qwen_modelopt_text_weights **,lie_error *);
void lie_qwen_modelopt_text_weights_close(lie_qwen_modelopt_text_weights **);
const lie_qwen_mlx_config *lie_qwen_modelopt_text_weights_config(const lie_qwen_modelopt_text_weights *);
const lie_weight_index *lie_qwen_modelopt_text_weights_index(const lie_qwen_modelopt_text_weights *);
const lie_qwen_modelopt_global_view *lie_qwen_modelopt_text_weights_global(const lie_qwen_modelopt_text_weights *);
const lie_qwen_modelopt_layer_view *lie_qwen_modelopt_text_weights_layer(const lie_qwen_modelopt_text_weights *,uint32_t);
const lie_qwen_modelopt_ple_view *lie_qwen_modelopt_text_weights_ple(const lie_qwen_modelopt_text_weights *,uint32_t);
/* Bind a verified ModelOpt shard catalogue to the shared C17 mapped HostTable
 * reader. Borrows catalogue/ngram/index through close; owns only row metadata
 * and affine shard views. Call lie_qwen_ple_weights_check or check_views before
 * gather. This performs no table payload read, mmap or GPU work. */
lie_status lie_qwen_ple_weights_open_modelopt(const lie_weight_index *,
    const lie_qwen_modelopt_ple_view *,lie_qwen_ple_weights **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
