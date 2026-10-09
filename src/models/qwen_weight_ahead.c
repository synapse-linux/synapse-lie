/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* _Reader.layer_names at TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
 * with frozen LICENSE/NOTICE retained. LIE metadata ownership is MIT. */
#include "lie/qwen_weight_ahead.h"
#include "qwen_weight_names.h"
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static lie_status ahead_layer(const lie_weight_index *idx,const lie_qwen_mlx_config *c,
    int32_t layer,uint32_t mtp,lie_weight_run_item *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    if(!c || !idx || !count || (capacity && !out) || layer<-1 ||
       (layer>=0 && (uint32_t)layer>=c->layers) || (layer==-1 && !mtp))
        return fail(e,LIE_INVALID,"Invalid original weight read-ahead layer");
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    char prefix[96];int length=layer==-1?snprintf(prefix,sizeof(prefix),"%smtp.",names.outer):
        snprintf(prefix,sizeof(prefix),"%slayers.%d.",names.model,layer);
    if(length<0 || (size_t)length>=sizeof(prefix))return fail(e,LIE_INVALID,"Weight layer prefix exceeds metadata bound");
    uint32_t total=lie_weight_index_get_stats(idx).tensors,found=0;
    for(uint32_t ordinal=0;ordinal<total;++ordinal) {
        size_t at=lie_weight_index_original(idx,ordinal);const lie_weight_info *info=lie_weight_index_at(idx,at);
        if(info && !strncmp(info->name,prefix,(size_t)length) && !strstr(info->name,".ngram_embedding."))++found;
    }
    *count=found;if(!out)return LIE_OK;
    if(found>capacity)return fail(e,LIE_BUFFER_SMALL,"Weight layer read-ahead metadata buffer is too small");
    uint32_t used=0;
    for(uint32_t ordinal=0;ordinal<total;++ordinal) {
        size_t at=lie_weight_index_original(idx,ordinal);const lie_weight_info *info=lie_weight_index_at(idx,at);
        if(!info || strncmp(info->name,prefix,(size_t)length) || strstr(info->name,".ngram_embedding."))continue;
        lie_weight_source source;lie_status s=lie_weight_index_source(idx,at,&source,e);if(s!=LIE_OK)return s;
        out[used++]=(lie_weight_run_item){at,source};
    }
    return LIE_OK;
}
lie_status lie_qwen_weight_ahead_layer(const lie_qwen_model_weights *w,int32_t layer,
    lie_weight_run_item *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(w);
    return ahead_layer(lie_qwen_model_weights_index(w),c,layer,c?c->mtp_layers:0,
        out,capacity,count,e);
}
lie_status lie_qwen_modelopt_weight_ahead_layer(const lie_qwen_modelopt_text_weights *w,
    uint32_t layer,lie_weight_run_item *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_modelopt_text_weights_config(w);
    if(!c || c->quant_kind!=LIE_QWEN_QUANT_MODELOPT || layer>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid ModelOpt read-ahead catalogue or layer");
    return ahead_layer(lie_qwen_modelopt_text_weights_index(w),c,(int32_t)layer,0,
        out,capacity,count,e);
}
lie_status lie_qwen_weight_ahead_queue(const lie_qwen_model_weights *w,lie_weight_ahead *ahead,int32_t layer,
    lie_weight_run_item *scratch,uint32_t capacity,lie_error *e) {
    if(!ahead || !scratch || !capacity)return fail(e,LIE_INVALID,"Missing original weight read-ahead queue scratch");
    uint32_t current=0,next=0;lie_status s=lie_qwen_weight_ahead_layer(w,layer,NULL,0,&current,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(w);int32_t following=-2;
    if(layer>=0) {
        if((uint32_t)layer+1<c->layers)following=layer+1;
        else if(c->mtp_layers)following=-1;
    }
    if(following!=-2) {s=lie_qwen_weight_ahead_layer(w,following,NULL,0,&next,e);if(s!=LIE_OK)return s;}
    if(current>capacity || next>capacity-current)return fail(e,LIE_BUFFER_SMALL,"Current/next layer read-ahead buffer is too small");
    s=lie_qwen_weight_ahead_layer(w,layer,scratch,capacity,&current,e);if(s!=LIE_OK)return s;
    if(following!=-2) {s=lie_qwen_weight_ahead_layer(w,following,scratch+current,capacity-current,&next,e);if(s!=LIE_OK)return s;}
    /* Original rd.queue(names) is called independently for each layer. Run
     * grouping must never merge physically adjacent current/next tensors.
     * A later admission failure preserves the first call's started work. */
    s=lie_weight_ahead_queue(ahead,scratch,current,e);if(s!=LIE_OK)return s;
    return following!=-2?lie_weight_ahead_queue(ahead,scratch+current,next,e):LIE_OK;
}
lie_status lie_qwen_modelopt_weight_ahead_queue(const lie_qwen_modelopt_text_weights *w,
    lie_weight_ahead *ahead,uint32_t layer,lie_weight_run_item *scratch,uint32_t capacity,lie_error *e) {
    if(!ahead || !scratch || !capacity)
        return fail(e,LIE_INVALID,"Missing ModelOpt read-ahead queue scratch");
    const lie_qwen_mlx_config *c=lie_qwen_modelopt_text_weights_config(w);
    uint32_t current=0,next=0;
    lie_status s=lie_qwen_modelopt_weight_ahead_layer(w,layer,NULL,0,&current,e);
    if(s!=LIE_OK)return s;
    uint32_t following=c && layer+1<c->layers;
    if(following) {
        s=lie_qwen_modelopt_weight_ahead_layer(w,layer+1,NULL,0,&next,e);
        if(s!=LIE_OK)return s;
    }
    if(current>capacity || next>capacity-current)
        return fail(e,LIE_BUFFER_SMALL,"ModelOpt current/next read-ahead metadata is too small");
    s=lie_qwen_modelopt_weight_ahead_layer(w,layer,scratch,capacity,&current,e);
    if(s!=LIE_OK)return s;
    if(following) {
        s=lie_qwen_modelopt_weight_ahead_layer(w,layer+1,scratch+current,capacity-current,&next,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_weight_ahead_queue(ahead,scratch,current,e);if(s!=LIE_OK)return s;
    return following?lie_weight_ahead_queue(ahead,scratch+current,next,e):LIE_OK;
}
