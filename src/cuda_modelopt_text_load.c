/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/weights.py::load ModelOpt text order.
 * This C17 composition borrows LIE's resident/source/reactive resource owner. */
#include "lie/cuda_modelopt_text_load.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status phase(const lie_cuda_modelopt_load_control *c,
    lie_cuda_modelopt_load_phase which,uint32_t ordinal,lie_error *e) {
    return c && c->before?c->before(c->context,which,ordinal,e):LIE_OK;
}
lie_status lie_cuda_modelopt_text_load(lie_cuda_qwen_weight_prepare *scope,
    const lie_qwen_modelopt_text_weights *host,lie_cuda_modelopt_text_weights *out,
    const lie_cuda_modelopt_load_control *control,lie_error *e) {
    const lie_qwen_mlx_config *config=lie_qwen_modelopt_text_weights_config(host);
    if(!scope || !config || !out || out->abi_version!=LIE_CUDA_MODELOPT_TEXT_LOAD_ABI ||
       out->struct_bytes!=sizeof(*out) || config->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       out->layer_capacity<config->layers || out->ple_capacity<config->ple_count ||
       !out->layer || (config->ple_count && (!out->ple || !out->ple_scale || !out->ple_scale_2)) ||
       out->loaded_layers || out->loaded_ple || out->submitted || out->failed ||
       out->embedding.embedding.data || out->tail.head.count || out->inv_freq.data ||
       !control || !control->before ||
       control->abi_version!=LIE_CUDA_MODELOPT_TEXT_LOAD_ABI ||
       control->struct_bytes!=sizeof(*control))
        return invalid(e,"Invalid ModelOpt text load owner or table hooks");
    lie_status s=lie_cuda_qwen_modelopt_norm_calibrate(scope,host,&out->norm,e);
    if(s!=LIE_OK)goto failed;
    const lie_qwen_modelopt_global_view *global=lie_qwen_modelopt_text_weights_global(host);
    s=lie_cuda_qwen_modelopt_embedding_prepare(scope,global,&out->embedding,e);
    if(s!=LIE_OK)goto failed;
    uint32_t ordinal=0;
    for(uint32_t i=0;i<config->layers;++i) {
        s=phase(control,LIE_MODELOPT_LOAD_LAYER_BEFORE,i,e);if(s!=LIE_OK)goto failed;
        const lie_qwen_modelopt_layer_view *layer=lie_qwen_modelopt_text_weights_layer(host,i);
        if(!layer) {s=invalid(e,"Missing ModelOpt decoder layer view");goto failed;}
        s=lie_cuda_qwen_modelopt_layer_prepare(scope,layer,out->norm.mode,out->layer+i,e);
        if(s!=LIE_OK)goto failed;
        ++out->loaded_layers;
        if(layer->ple_ordinal!=UINT32_MAX) {
            if(layer->ple_ordinal!=ordinal || ordinal>=config->ple_count) {
                s=invalid(e,"ModelOpt PLE layer order differs from catalogue");goto failed;
            }
            const lie_qwen_modelopt_ple_view *ple=lie_qwen_modelopt_text_weights_ple(host,ordinal);
            s=lie_cuda_qwen_modelopt_ple_check(scope,ple,e);if(s!=LIE_OK)goto failed;
            s=phase(control,LIE_MODELOPT_LOAD_PLE_MAP,ordinal,e);if(s!=LIE_OK)goto failed;
            /* ModelOpt stage_ple_rows materializes FP8/NVFP4 tables as BF16
             * rows on HOST, including their global table scale. The pinned
             * glue.ple_embed_bf16 has no scale argument, so the device embed
             * always receives identity scale. The mapped PLE table owner
             * reads/applies the source scalar while constructing its table. */
            out->ple_scale[ordinal]=1.f;
            out->ple_scale_2[ordinal]=1.f;
            if(ple->kind==LIE_QWEN_PLE_NVFP4) {
                s=lie_cuda_qwen_modelopt_ple_scale(scope,ple,1,out->ple_scale_2+ordinal,e);
                if(s!=LIE_OK)goto failed;
            }
            s=phase(control,LIE_MODELOPT_LOAD_PLE_START,ordinal,e);if(s!=LIE_OK)goto failed;
            s=lie_cuda_qwen_modelopt_ple_prepare(scope,ple,out->norm.mode,out->ple+ordinal,e);
            if(s!=LIE_OK)goto failed;
            ++out->loaded_ple;++ordinal;
        }
        s=phase(control,LIE_MODELOPT_LOAD_LAYER_AFTER,i,e);if(s!=LIE_OK)goto failed;
    }
    if(ordinal!=config->ple_count) {s=invalid(e,"ModelOpt decoder omitted attached PLE");goto failed;}
    s=lie_cuda_qwen_modelopt_tail_prepare(scope,global,out->norm.mode,&out->tail,e);
    if(s!=LIE_OK)goto failed;
    s=phase(control,LIE_MODELOPT_LOAD_DRAFT,0,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span frequencies={0};
    s=lie_cuda_qwen_rope_prepare(scope,config->rope_theta,&frequencies,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_rope_transfer(scope,&out->inv_freq,e);if(s!=LIE_OK)goto failed;
    out->submitted=1;return LIE_OK;
failed:out->failed=1;return s;
}
