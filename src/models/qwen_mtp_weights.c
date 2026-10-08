/* SPDX-License-Identifier: MIT */
/* Original MLX MTPW composition/norm convention: TensorFold v0.6.1
 * qwen4_exp/cuda/weights.py, pin17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * TensorFold MIT notice is retained in third_party/TensorFold-LICENSE.
 * Bounded C17 catalogue/I/O/arena ownership is first-party. No CPU forward. */
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_weight_sources.h"
#include "qwen_weight_plan.h"
#include "qwen_weight_names.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE binary32 required");
struct lie_qwen_mtp_weights {
    const lie_weight_index *index;
    lie_affine4 *fc[2];
    size_t norms[2];
    lie_qwen_layer_weights layer;
    lie_qwen_hc_weights *mixer;
    lie_qwen_mtp_weight_view view;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
void lie_qwen_mtp_weights_close(lie_qwen_mtp_weights **out) {
    if(!out || !*out)return;
    lie_qwen_mtp_weights *w=*out;
    for(unsigned i=0;i<2;++i) { lie_affine4_close(&w->fc[i]);lie_qwen_hc_weights_close(&w->layer.hc[i]); }
    lie_qwen_attn_weights_close(&w->layer.attention);lie_qwen_moe_weights_close(&w->layer.moe);
    lie_qwen_hc_weights_close(&w->mixer);free(w);*out=NULL;
}
lie_status lie_qwen_mtp_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_mtp_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || c->mtp_layers!=1 || !c->hidden || c->hidden>65536 || c->hidden%512 ||
       !c->hc_streams || c->hc_streams>8 || (c->hc_streams&(c->hc_streams-1)) || c->bits!=4 || c->group_size!=32)
        return fail(e,LIE_INVALID,"Unsupported Qwen MTP checkpoint geometry or handle");
    lie_qwen_mtp_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen MTP catalogue");
    w->index=idx;lie_status s;
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    const char *fc[]={"mtp.fc_embedding","mtp.fc_hidden"};
    const char *norm[]={"mtp.pre_fc_norm_embedding.weight","mtp.pre_fc_norm_hidden.weight"};
    const uint32_t dims[]={c->hidden,c->hidden*c->hc_streams};
    lie_qwen_model_weight_group *g=&w->view.group;
    for(unsigned i=0;i<2;++i) {
        char key[160];snprintf(key,sizeof(key),"%s%s",names.outer,fc[i]);
        s=lie_weight_index_affine4(idx,key,&w->fc[i],e);if(s!=LIE_OK)goto error;
        if(lie_affine4_rows(w->fc[i])!=c->hidden || lie_affine4_columns(w->fc[i])!=c->hidden) {
            s=fail(e,LIE_INVALID,"Qwen MTP FC shape differs from configuration");goto error;
        }
        s=lie_affine4_plan(c->hidden,c->hidden,0,&w->view.fc_raw[i],e);if(s!=LIE_OK)goto error;
        s=lie_affine4_plan(c->hidden,c->hidden,1,&w->view.fc_frag[i],e);if(s!=LIE_OK)goto error;
        snprintf(key,sizeof(key),"%s%s",names.outer,norm[i]);
        w->norms[i]=lie_weight_index_find(idx,key);const lie_weight_info *n=lie_weight_index_at(idx,w->norms[i]);
        if(!n || n->dtype!=LIE_WEIGHT_BF16 || n->rank!=1 || n->shape[0]!=dims[i]) {
            s=fail(e,LIE_INVALID,"Expected Qwen MTP BF16 norm vector");goto error;
        }
        w->view.norm_bytes[i]=(size_t)dims[i]*4;
        if(!qwp_add(&g->payload_bytes,w->view.fc_raw[i].bytes) || !qwp_add(&g->payload_bytes,n->bytes) ||
           !qwp_matrix(g,w->view.fc_raw[i],w->view.fc_frag[i]))goto overflow;
    }
    for(unsigned i=0;i<2;++i)if(!qwp_object(g,w->view.norm_bytes[i],w->view.norm_bytes[i]))goto overflow;
    const char *hc[]={"mtp.layers.0.attn_hyper_connection","mtp.layers.0.mlp_hyper_connection"};
    for(unsigned i=0;i<2;++i) {
        char key[160];snprintf(key,sizeof(key),"%s%s",names.outer,hc[i]);
        s=lie_qwen_hc_weights_open(idx,c,key,1,&w->layer.hc[i],e);if(s!=LIE_OK)goto error;
        s=lie_qwen_hc_weights_layout(w->layer.hc[i],&w->layer.hc_layout[i],e);if(s!=LIE_OK)goto error;
    }
    char key[160];snprintf(key,sizeof(key),"%smtp.layers.0.self_attn",names.outer);
    s=lie_qwen_attn_weights_open_named(idx,c,key,&w->layer.attention,e);if(s!=LIE_OK)goto error;
    s=lie_qwen_attn_weights_layout(w->layer.attention,&w->layer.attention_layout,e);if(s!=LIE_OK)goto error;
    snprintf(key,sizeof(key),"%smtp.layers.0.mlp",names.outer);
    s=lie_qwen_moe_weights_open(idx,c,key,&w->layer.moe,e);if(s!=LIE_OK)goto error;
    s=lie_qwen_moe_weights_layout(w->layer.moe,&w->layer.moe_layout,e);if(s!=LIE_OK)goto error;
    snprintf(key,sizeof(key),"%smtp.hyper_connection_mixer",names.outer);
    s=lie_qwen_hc_weights_open(idx,c,key,0,&w->mixer,e);if(s!=LIE_OK)goto error;
    s=lie_qwen_hc_weights_layout(w->mixer,&w->view.mixer_layout,e);if(s!=LIE_OK)goto error;
    lie_qwen_model_weight_group layer={0};
    if(!qwp_layer(&layer,&w->layer) || !qwp_add(&g->payload_bytes,layer.payload_bytes) ||
       !qwp_object(g,layer.packed_bytes,layer.staging_bytes) || !qwp_hc(g,&w->view.mixer_layout) ||
       g->packed_bytes>SIZE_MAX || g->staging_bytes>SIZE_MAX || layer.temporary_device_bytes>SIZE_MAX)goto overflow;
    g->temporary_device_bytes=layer.temporary_device_bytes;
    w->view.layer=&w->layer;w->view.mixer=w->mixer;*out=w;return LIE_OK;
overflow:s=fail(e,LIE_RESOURCE_LIMIT,"Qwen MTP weight plan overflows addressable storage");
error:lie_qwen_mtp_weights_close(&w);return s;
}
lie_status lie_qwen_mtp_weights_sources(const lie_qwen_mtp_weights *w,lie_qwen_mtp_sources *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid MTP source view request");
    lie_qwen_mtp_sources v={.fc={w->fc[0],w->fc[1]}};
    for(unsigned i=0;i<2;++i) {
        lie_status s=lie_weight_index_component(w->index,w->norms[i],v.norm+i,e);if(s!=LIE_OK)return s;
    }
    *out=v;return LIE_OK;
}
lie_status lie_qwen_mtp_weights_view(const lie_qwen_mtp_weights *w,lie_qwen_mtp_weight_view *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid Qwen MTP view request");
    *out=w->view;return LIE_OK;
}
lie_status lie_qwen_mtp_weights_matrix(const lie_qwen_mtp_weights *w,unsigned which,void *dst,size_t bytes,lie_error *e) {
    if(!w || which>1)return fail(e,LIE_INVALID,"Invalid Qwen MTP FC selection");
    const lie_affine4 *matrix[]={w->fc[which]};return lie_affine4_stack_read(matrix,1,dst,bytes,e);
}
lie_status lie_qwen_mtp_weights_norm(const lie_qwen_mtp_weights *w,unsigned which,lie_qwen_norm_mode mode,void *dst,size_t bytes,lie_error *e) {
    if(!w || which>1 || !dst || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) ||
       w->view.norm_bytes[which]>UINTPTR_MAX-(uintptr_t)dst)
        return fail(e,LIE_INVALID,"Invalid Qwen MTP norm destination or convention");
    if(bytes<w->view.norm_bytes[which])return fail(e,LIE_BUFFER_SMALL,"Qwen MTP norm destination is too small");
    const lie_weight_info *n=lie_weight_index_at(w->index,w->norms[which]);unsigned char raw[4096];
    for(uint64_t at=0;at<n->bytes;) {
        size_t count=(size_t)(n->bytes-at);if(count>sizeof(raw))count=sizeof(raw);
        lie_status s=lie_weight_index_read(w->index,w->norms[which],at,raw,count,e);if(s!=LIE_OK)return s;
        for(size_t j=0;j<count;j+=2) {
            uint32_t bits=((uint32_t)raw[j]|((uint32_t)raw[j+1]<<8))<<16;float value;memcpy(&value,&bits,4);
            if(!isfinite(value))return fail(e,LIE_INVALID,"Nonfinite Qwen MTP normalization weight");
            if(mode==LIE_QWEN_NORM_DELTA)value=1.0f+value;
            memcpy(&bits,&value,4);unsigned char *out=(unsigned char*)dst+2*(at+j);
            for(unsigned k=0;k<4;++k)out[k]=(unsigned char)(bits>>(8*k));
        }
        at+=count;
    }
    return lie_weight_index_read(w->index,w->norms[which],0,NULL,0,e);
}
