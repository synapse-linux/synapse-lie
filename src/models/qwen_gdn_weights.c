/* SPDX-License-Identifier: MIT */
#include "lie/qwen_gdn_weights.h"
#include "lie/qwen_weight_sources.h"
#include "qwen_weight_names.h"
#include <stdio.h>
#include <stdlib.h>
struct lie_qwen_gdn_weights {
    const lie_weight_index *index;
    lie_affine4 *matrix[5];
    size_t parameter[4];
    uint32_t nv,key_rows,value_rows,conv_rows,conv_kernel;
    lie_qwen_gdn_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return s; }
void lie_qwen_gdn_weights_close(lie_qwen_gdn_weights **p) {
    if (p && *p) { for (unsigned i=0;i<5;++i) lie_affine4_close(&(*p)->matrix[i]);free(*p);*p=NULL; }
}
lie_status lie_qwen_gdn_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,uint32_t layer,
                                    lie_qwen_gdn_weights **out,lie_error *e) {
    if (!idx || !c || !out || *out || layer>=c->layers || layer>=LIE_QWEN_MLX_LAYERS || c->layer_types[layer]!=LIE_QWEN_LINEAR ||
        !c->hidden || c->hidden>1048576 || c->hidden%32 || c->key_dim!=128 || c->value_dim!=128 || c->conv_kernel!=4 ||
        !((c->key_heads==16 && c->value_heads==48) || (c->key_heads==8 && c->value_heads==24)) || c->bits!=4 || c->group_size!=32)
        return fail(e,LIE_INVALID,"Unsupported Qwen DeltaNet weight geometry or handle");
    lie_qwen_gdn_weights *w=calloc(1,sizeof(*w));if (!w) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate DeltaNet weight binding");
    w->index=idx;w->nv=c->value_heads;uint32_t channels=(2*c->key_heads+c->value_heads)*128;
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    w->key_rows=c->key_heads*c->key_dim;w->value_rows=c->value_heads*c->value_dim;
    w->conv_rows=channels;w->conv_kernel=c->conv_kernel;
    const char *matrices[]={"in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"};
    const uint32_t rows[]={channels,c->value_heads*128,c->value_heads,c->value_heads,c->hidden};lie_status s=LIE_OK;
    for (unsigned i=0;i<5;++i) {
        char name[160];snprintf(name,sizeof(name),"%slayers.%u.linear_attn.%s",names.model,layer,matrices[i]);
        s=lie_weight_index_affine4(idx,name,&w->matrix[i],e);if (s!=LIE_OK) goto error;
        if (lie_affine4_rows(w->matrix[i])!=rows[i] || lie_affine4_columns(w->matrix[i])!=(i==4?c->value_heads*128:c->hidden)) {
            s=fail(e,LIE_INVALID,"Qwen DeltaNet matrix shape differs from configuration");goto error;
        }
    }
    const char *parameters[]={"conv1d.weight","A_log","dt_bias","norm.weight"};
    for (unsigned i=0;i<4;++i) {
        char name[160];snprintf(name,sizeof(name),"%slayers.%u.linear_attn.%s",names.model,layer,parameters[i]);
        w->parameter[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->parameter[i]);
        int good=p && p->dtype==LIE_WEIGHT_BF16;
        if (good) good=i==0?(p->rank==3 && p->shape[0]==channels && p->shape[1]==4 && p->shape[2]==1):
            (p->rank==1 && p->shape[0]==(i==3?128:c->value_heads));
        if (!good) { s=fail(e,LIE_INVALID,"Expected Qwen BF16 convolution/gate/norm parameter shape");goto error; }
        w->layout.payload_bytes+=p->bytes;
    }
    const lie_affine4 *stack[]={w->matrix[0],w->matrix[1],w->matrix[2],w->matrix[3]};
    s=lie_affine4_stack_plan(stack,4,&w->layout.input_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(w->layout.input_raw.rows,c->hidden,1,&w->layout.input_frag,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hidden,c->value_heads*128,0,&w->layout.output_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hidden,c->value_heads*128,1,&w->layout.output_frag,e);if (s!=LIE_OK) goto error;
    w->layout.payload_bytes+=w->layout.input_raw.bytes+w->layout.output_raw.bytes;
    w->layout.a_log_offset=(size_t)channels*4*2;w->layout.dt_bias_offset=w->layout.a_log_offset+c->value_heads*4;
    w->layout.norm_offset=w->layout.dt_bias_offset+c->value_heads*4;w->layout.parameter_bytes=w->layout.norm_offset+128*2;
    *out=w;return LIE_OK;
error:lie_qwen_gdn_weights_close(&w);return s;
}
lie_status lie_qwen_gdn_weights_sources(const lie_qwen_gdn_weights *w,lie_qwen_branch_sources *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid GDN source view request");
    lie_qwen_branch_sources v={.key_rows=w->key_rows,.value_rows=w->value_rows,
        .conv_rows=w->conv_rows,.conv_kernel=w->conv_kernel};
    for(unsigned i=0;i<5;++i)v.matrix[i]=w->matrix[i];
    for(unsigned i=0;i<4;++i) {
        lie_status s=lie_weight_index_component(w->index,w->parameter[i],v.parameter+i,e);if(s!=LIE_OK)return s;
    }
    *out=v;return LIE_OK;
}
lie_status lie_qwen_gdn_weights_layout(const lie_qwen_gdn_weights *w,lie_qwen_gdn_weight_layout *out,lie_error *e) {
    if (!w || !out) return fail(e,LIE_INVALID,"Invalid DeltaNet weight layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_gdn_weights_matrix(const lie_qwen_gdn_weights *w,unsigned output,void *dst,size_t bytes,lie_error *e) {
    if (!w || output>1) return fail(e,LIE_INVALID,"Invalid DeltaNet matrix selection");
    const lie_affine4 *a[]={w->matrix[0],w->matrix[1],w->matrix[2],w->matrix[3],w->matrix[4]};
    return lie_affine4_stack_read(a+(output?4:0),output?1:4,dst,bytes,e);
}
lie_status lie_qwen_gdn_weights_parameters(const lie_qwen_gdn_weights *w,void *dst,size_t bytes,lie_error *e) {
    if (!w || !dst || w->layout.parameter_bytes>UINTPTR_MAX-(uintptr_t)dst) return fail(e,LIE_INVALID,"Invalid DeltaNet parameter destination");
    if (bytes<w->layout.parameter_bytes) return fail(e,LIE_BUFFER_SMALL,"DeltaNet parameter destination is too small");
    const size_t offsets[]={0,w->layout.a_log_offset,w->layout.dt_bias_offset,w->layout.norm_offset};
    for (unsigned i=0;i<4;++i) {
        const lie_weight_info *p=lie_weight_index_at(w->index,w->parameter[i]);unsigned char raw[96];
        unsigned char *out=(unsigned char*)dst+offsets[i];
        lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,(i==1 || i==2)?raw:out,p->bytes,e);if (s!=LIE_OK) return s;
        if (i==1 || i==2) for (unsigned j=0;j<w->nv;++j) {
            out[4*j]=out[4*j+1]=0;out[4*j+2]=raw[2*j];out[4*j+3]=raw[2*j+1];
        }
    }
    for (unsigned i=0;i<4;++i) {
        lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,NULL,0,e);if (s!=LIE_OK) return s;
    }
    return LIE_OK;
}
