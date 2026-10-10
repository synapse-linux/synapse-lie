/* SPDX-License-Identifier: MIT */
/* ModelOpt MoE tensor selection from pinned qwen4_exp/cuda/weights.py::moe_nvfp4. */
#include "lie/qwen_modelopt_moe_weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_qwen_modelopt_moe_weights {
    lie_qwen_modelopt_moe_view view;
    lie_qwen_nvfp4_projection *routed;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int key(char *dst,size_t cap,const char *stem,const char *suffix) {
    int n=snprintf(dst,cap,"%s%s",stem,suffix);
    return n>=0 && (size_t)n<cap && (size_t)n<=LIE_WEIGHT_NAME_LIMIT;
}
static int scalar(const lie_weight_info *t) {
    if(!t)return 0;
    for(uint32_t i=0;i<t->rank;++i)if(t->shape[i]!=1)return 0;
    return 1;
}
static lie_status component(const lie_weight_index *idx,const char *name,
                            lie_weight_component *out,lie_error *e) {
    size_t i=lie_weight_index_find(idx,name);
    if(i==SIZE_MAX)return fail(e,LIE_INVALID,"Missing ModelOpt expert tensor");
    return lie_weight_index_component(idx,i,out,e);
}
static lie_status projection(const lie_weight_index *idx,const char *stem,uint32_t rows,uint32_t columns,
                             lie_qwen_nvfp4_projection *out,lie_error *e) {
    if(!rows || !columns || rows%32 || columns%32)
        return fail(e,LIE_INVALID,"Invalid routed NVFP4 matrix geometry");
    char name[LIE_WEIGHT_NAME_LIMIT+1];lie_qwen_nvfp4_projection p={.rows=rows,.columns=columns};
    if(!key(name,sizeof(name),stem,".weight"))return fail(e,LIE_INVALID,"NVFP4 weight name too long");
    lie_status st=component(idx,name,&p.codes,e);if(st!=LIE_OK)return st;
    if(p.codes.info->dtype!=LIE_WEIGHT_U8 || p.codes.info->rank!=2 ||
       p.codes.info->shape[0]!=rows || p.codes.info->shape[1]!=columns/2)
        return fail(e,LIE_INVALID,"Expected packed U8 NVFP4 expert codes");
    if(!key(name,sizeof(name),stem,".weight_scale"))return fail(e,LIE_INVALID,"NVFP4 block scale name too long");
    st=component(idx,name,&p.block_scale,e);if(st!=LIE_OK)return st;
    /* nvfp4/experts.py::pack checks the scale shape, then views its storage
     * as U8 without checking the original dtype. Preserve every 1-byte source
     * representation admitted by that operation. */
    if((p.block_scale.info->dtype!=LIE_WEIGHT_BOOL && p.block_scale.info->dtype!=LIE_WEIGHT_U8 &&
        p.block_scale.info->dtype!=LIE_WEIGHT_I8 && p.block_scale.info->dtype!=LIE_WEIGHT_F8_E4M3) ||
       p.block_scale.info->rank!=2 || p.block_scale.info->shape[0]!=rows ||
       p.block_scale.info->shape[1]!=columns/16)
        return fail(e,LIE_INVALID,"Expected byte-viewable NVFP4 scales per 16 inputs");
    if(!key(name,sizeof(name),stem,".weight_scale_2"))return fail(e,LIE_INVALID,"NVFP4 global scale name too long");
    st=component(idx,name,&p.global_scale,e);if(st!=LIE_OK)return st;
    if(!scalar(p.global_scale.info))return fail(e,LIE_INVALID,"Expected one FP32-convertible NVFP4 global scale");
    *out=p;return LIE_OK;
}
static lie_status raw_matrix(const lie_weight_index *idx,const char *name,uint32_t rows,uint32_t columns,
                             lie_weight_component *out,lie_error *e) {
    lie_status st=component(idx,name,out,e);if(st!=LIE_OK)return st;
    const lie_weight_info *t=out->info;
    if(t->rank!=2 || t->shape[0]!=rows || t->shape[1]!=columns)
        return fail(e,LIE_INVALID,"Invalid ModelOpt BF16-convertible MoE matrix");
    return LIE_OK;
}
static lie_status raw_reshape_vector(const lie_weight_index *idx,const char *name,uint32_t count,
                                     lie_weight_component *out,lie_error *e) {
    lie_status st=component(idx,name,out,e);if(st!=LIE_OK)return st;
    const lie_weight_info *t=out->info;uint64_t got=1;
    for(uint32_t i=0;i<t->rank;++i) {
        if(!t->shape[i] || got>count/t->shape[i])
            return fail(e,LIE_INVALID,"Invalid ModelOpt shared gate reshape");
        got*=t->shape[i];
    }
    if(got!=count)return fail(e,LIE_INVALID,"Invalid ModelOpt shared gate reshape");
    return LIE_OK;
}
void lie_qwen_modelopt_moe_weights_close(lie_qwen_modelopt_moe_weights **out) {
    if(!out || !*out)return;
    free((*out)->routed);free(*out);*out=NULL;
}
lie_status lie_qwen_modelopt_moe_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,
                                               const char *stem,lie_qwen_modelopt_moe_weights **out,
                                               lie_error *e) {
    if(!idx || !c || c->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !stem || !*stem || !out || *out ||
       !c->experts || c->experts>1023 || !c->hidden || !c->moe_width || !c->shared_width ||
       c->hidden%32 || c->moe_width%32 ||
       strlen(stem)>LIE_WEIGHT_NAME_LIMIT)
        return fail(e,LIE_INVALID,"Invalid ModelOpt MoE binding request");
    lie_qwen_modelopt_moe_weights *w=calloc(1,sizeof(*w));
    if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt MoE binding");
    w->routed=calloc((size_t)c->experts*3,sizeof(*w->routed));
    if(!w->routed) {lie_qwen_modelopt_moe_weights_close(&w);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate NVFP4 expert bindings");}
    w->view.experts=c->experts;w->view.dims=c->hidden;w->view.width=c->moe_width;w->view.shared_width=c->shared_width;
    char name[LIE_WEIGHT_NAME_LIMIT+1],base[LIE_WEIGHT_NAME_LIMIT+1];
    lie_status st=LIE_OK;
    if(!key(name,sizeof(name),stem,".gate.weight"))goto invalid_name;
    st=raw_matrix(idx,name,c->experts,c->hidden,&w->view.router,e);if(st!=LIE_OK)goto error;
    if(!key(name,sizeof(name),stem,".shared_expert_gate.weight"))goto invalid_name;
    st=raw_reshape_vector(idx,name,c->hidden,&w->view.shared_gate,e);if(st!=LIE_OK)goto error;
    const char *shared_suffix[]={".shared_expert.gate_proj",".shared_expert.up_proj",
                                 ".shared_expert.down_proj"};
    char shared[3][LIE_WEIGHT_NAME_LIMIT+1];
    for(uint32_t m=0;m<3;++m)
        if(!key(shared[m],sizeof(shared[m]),stem,shared_suffix[m]))goto invalid_name;
    if(!key(name,sizeof(name),shared[0],".weight"))goto invalid_name;
    const lie_weight_info *gate=lie_weight_index_at(idx,lie_weight_index_find(idx,name));
    if(!gate) {st=fail(e,LIE_INVALID,"Missing ModelOpt shared gate projection");goto error;}
    w->view.shared_fp8_route=gate->dtype==LIE_WEIGHT_F8_E4M3;
    if(w->view.shared_fp8_route) {
        const char *gu[]={shared[0],shared[1]};
        st=lie_qwen_dense_face_bind(idx,gu,2,&w->view.shared_gate_up,e);if(st!=LIE_OK)goto error;
        const char *dn[]={shared[2]};
        st=lie_qwen_dense_face_bind(idx,dn,1,&w->view.shared_down,e);if(st!=LIE_OK)goto error;
        for(uint32_t m=0;m<3;++m) {
            const lie_qwen_dense_weight *p=m==2?&w->view.shared_down.part[0]:&w->view.shared_gate_up.part[m];
            uint32_t rows=m==2?c->hidden:c->shared_width;
            uint32_t cols=m==2?c->shared_width:c->hidden;
            if(p->rows!=rows || p->columns!=cols) {st=fail(e,LIE_INVALID,"ModelOpt shared expert shape differs from config");goto error;}
        }
    } else for(uint32_t m=0;m<3;++m) {
        if(!key(name,sizeof(name),shared[m],".weight"))goto invalid_name;
        uint32_t rows=m==2?c->hidden:c->shared_width;
        uint32_t cols=m==2?c->shared_width:c->hidden;
        st=raw_matrix(idx,name,rows,cols,&w->view.shared_plain[m],e);if(st!=LIE_OK)goto error;
    }
    const char *parts[]={"gate_proj","up_proj","down_proj"};
    for(uint32_t expert=0;expert<c->experts;++expert)for(uint32_t m=0;m<3;++m) {
        int n=snprintf(base,sizeof(base),"%s.experts.%u.%s",stem,expert,parts[m]);
        if(n<0 || (size_t)n>=sizeof(base) || (size_t)n>LIE_WEIGHT_NAME_LIMIT-16)goto invalid_name;
        uint32_t rows=m==2?c->hidden:c->moe_width;
        uint32_t cols=m==2?c->moe_width:c->hidden;
        st=projection(idx,base,rows,cols,&w->routed[(size_t)expert*3+m],e);if(st!=LIE_OK)goto error;
    }
    *out=w;return LIE_OK;
invalid_name:st=fail(e,LIE_INVALID,"ModelOpt expert tensor name too long");
error:lie_qwen_modelopt_moe_weights_close(&w);return st;
}
lie_status lie_qwen_modelopt_moe_weights_view(const lie_qwen_modelopt_moe_weights *w,
                                               lie_qwen_modelopt_moe_view *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt MoE view request");
    *out=w->view;return LIE_OK;
}
lie_status lie_qwen_modelopt_moe_weights_projection(const lie_qwen_modelopt_moe_weights *w,
                                                     uint32_t expert,uint32_t matrix,
                                                     lie_qwen_nvfp4_projection *out,lie_error *e) {
    if(!w || !out || expert>=w->view.experts || matrix>2)
        return fail(e,LIE_INVALID,"Invalid routed NVFP4 projection request");
    *out=w->routed[(size_t)expert*3+matrix];return LIE_OK;
}
