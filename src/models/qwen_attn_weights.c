/* SPDX-License-Identifier: MIT */
/* Tensor stack/norm/rotary loading follows TensorFold weights.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c (MIT).
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE.
 * Bounded I/O, layouts and ownership are LIE-owned. */
#include "lie/qwen_attn_weights.h"
#include "lie/qwen_weight_sources.h"
#include "qwen_weight_names.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE binary32 required");
struct lie_qwen_attn_weights {
    const lie_weight_index *index;
    lie_affine4 *matrix[5];
    size_t parameter[4];
    double theta;
    lie_qwen_attn_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return s; }
void lie_qwen_attn_weights_close(lie_qwen_attn_weights **p) {
    if (p && *p) { for (unsigned i=0;i<5;++i) lie_affine4_close(&(*p)->matrix[i]);free(*p);*p=NULL; }
}
lie_status lie_qwen_attn_weights_open_named(const lie_weight_index *idx,const lie_qwen_mlx_config *c,const char *stem,lie_qwen_attn_weights **out,lie_error *e) {
    if (!idx || !c || !out || *out || !stem || !*stem || strlen(stem)>LIE_WEIGHT_NAME_LIMIT-40 ||
        !c->hidden || c->hidden>1048576 || c->hidden%32 || c->heads!=24 || c->kv_heads!=2 || c->head_dim!=256 || c->index_heads!=4 ||
        c->index_kv_heads!=1 || c->index_dim!=128 || c->index_budget!=2048 || c->index_ratio!=4 || c->rotary_dim!=64 ||
        !isfinite(c->rope_theta) || c->rope_theta<1 || c->rope_theta>1e12 || c->bits!=4 || c->group_size!=32)
        return fail(e,LIE_INVALID,"Unsupported Qwen attention weight geometry or handle");
    lie_qwen_attn_weights *w=calloc(1,sizeof(*w));if (!w) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate attention weight binding");
    w->index=idx;w->theta=c->rope_theta;const char *matrices[]={"q_proj","k_proj","v_proj","indexer.index_qk_proj","o_proj"};
    const uint32_t rows[]={12288,512,512,640,c->hidden};lie_status s=LIE_OK;
    for (unsigned i=0;i<5;++i) {
        char name[LIE_WEIGHT_NAME_LIMIT+1];snprintf(name,sizeof(name),"%s.%s",stem,matrices[i]);
        s=lie_weight_index_affine4(idx,name,&w->matrix[i],e);if (s!=LIE_OK) goto error;
        if (lie_affine4_rows(w->matrix[i])!=rows[i] || lie_affine4_columns(w->matrix[i])!=(i==4?6144:c->hidden)) {
            s=fail(e,LIE_INVALID,"Qwen attention matrix shape differs from configuration");goto error;
        }
    }
    const char *parameters[]={"q_norm.weight","k_norm.weight","indexer.q_layernorm.weight","indexer.k_layernorm.weight"};
    for (unsigned i=0;i<4;++i) {
        char name[LIE_WEIGHT_NAME_LIMIT+1];snprintf(name,sizeof(name),"%s.%s",stem,parameters[i]);
        w->parameter[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->parameter[i]);
        if (!p || p->dtype!=LIE_WEIGHT_BF16 || p->rank!=1 || p->shape[0]!=(i<2?256:128)) { s=fail(e,LIE_INVALID,"Expected Qwen BF16 attention norm vector");goto error; }
        w->layout.payload_bytes+=p->bytes;
    }
    const lie_affine4 *stack[]={w->matrix[0],w->matrix[1],w->matrix[2],w->matrix[3]};
    s=lie_affine4_stack_plan(stack,4,&w->layout.input_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(13952,c->hidden,1,&w->layout.input_frag,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hidden,6144,0,&w->layout.output_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hidden,6144,1,&w->layout.output_frag,e);if (s!=LIE_OK) goto error;
    w->layout.payload_bytes+=w->layout.input_raw.bytes+w->layout.output_raw.bytes;
    w->layout.k_offset=1024;w->layout.iq_offset=2048;w->layout.ik_offset=2560;w->layout.inv_offset=3072;w->layout.parameter_bytes=3200;
    *out=w;return LIE_OK;
error:lie_qwen_attn_weights_close(&w);return s;
}
lie_status lie_qwen_attn_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,uint32_t layer,lie_qwen_attn_weights **out,lie_error *e) {
    if (!c || layer>=c->layers || layer>=LIE_QWEN_MLX_LAYERS || c->layer_types[layer]!=LIE_QWEN_ATTENTION)
        return fail(e,LIE_INVALID,"Unsupported Qwen attention layer");
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    char stem[160];snprintf(stem,sizeof(stem),"%slayers.%u.self_attn",names.model,layer);
    return lie_qwen_attn_weights_open_named(idx,c,stem,out,e);
}
lie_status lie_qwen_attn_weights_sources(const lie_qwen_attn_weights *w,lie_qwen_branch_sources *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid attention source view request");
    lie_qwen_branch_sources v={.rope_theta=w->theta};
    for(unsigned i=0;i<5;++i)v.matrix[i]=w->matrix[i];
    for(unsigned i=0;i<4;++i) {
        lie_status s=lie_weight_index_component(w->index,w->parameter[i],v.parameter+i,e);if(s!=LIE_OK)return s;
    }
    *out=v;return LIE_OK;
}
lie_status lie_qwen_attn_weights_layout(const lie_qwen_attn_weights *w,lie_qwen_attn_weight_layout *out,lie_error *e) {
    if (!w || !out) return fail(e,LIE_INVALID,"Invalid attention weight layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_attn_weights_matrix(const lie_qwen_attn_weights *w,unsigned output,void *dst,size_t bytes,lie_error *e) {
    if (!w || output>1) return fail(e,LIE_INVALID,"Invalid attention matrix selection");
    const lie_affine4 *a[]={w->matrix[0],w->matrix[1],w->matrix[2],w->matrix[3],w->matrix[4]};
    return lie_affine4_stack_read(a+(output?4:0),output?1:4,dst,bytes,e);
}
static void store(unsigned char *p,float v) { uint32_t bits;memcpy(&bits,&v,4);for (unsigned i=0;i<4;++i) p[i]=(unsigned char)(bits>>(8*i)); }
lie_status lie_qwen_attn_weights_parameters(const lie_qwen_attn_weights *w,lie_qwen_norm_mode mode,void *dst,size_t bytes,lie_error *e) {
    if (!w || !dst || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || w->layout.parameter_bytes>UINTPTR_MAX-(uintptr_t)dst)
        return fail(e,LIE_INVALID,"Invalid attention parameter destination or norm convention");
    if (bytes<w->layout.parameter_bytes) return fail(e,LIE_BUFFER_SMALL,"Attention parameter destination is too small");
    const size_t offsets[]={0,1024,2048,2560};
    for (unsigned i=0;i<4;++i) {
        const lie_weight_info *p=lie_weight_index_at(w->index,w->parameter[i]);unsigned char raw[512];
        lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,raw,p->bytes,e);if (s!=LIE_OK) return s;
        for (size_t j=0;j<p->bytes/2;++j) {
            uint32_t bits=((uint32_t)raw[2*j]|((uint32_t)raw[2*j+1]<<8))<<16;float v;memcpy(&v,&bits,4);
            if (!isfinite(v)) return fail(e,LIE_INVALID,"Nonfinite attention normalization weight");
            store((unsigned char*)dst+offsets[i]+j*4,mode==LIE_QWEN_NORM_DELTA?1.0f+v:v);
        }
    }
    for (unsigned i=0;i<32;++i) store((unsigned char*)dst+w->layout.inv_offset+i*4,(float)pow(w->theta,-(double)i/32));
    for (unsigned i=0;i<4;++i) { lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,NULL,0,e);if (s!=LIE_OK) return s; }
    return LIE_OK;
}
