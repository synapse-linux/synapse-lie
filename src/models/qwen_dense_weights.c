/* SPDX-License-Identifier: MIT */
/* ModelOpt dense/face metadata follows pinned TensorFold qwen4_exp/cuda/weights.py. */
#include "lie/qwen_dense_weights.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int name(char *dst,size_t cap,const char *stem,const char *suffix) {
    int n=snprintf(dst,cap,"%s%s",stem,suffix);
    return n>=0 && (size_t)n<cap && (size_t)n<=LIE_WEIGHT_NAME_LIMIT;
}
static int plain(lie_weight_dtype t) {
    return t==LIE_WEIGHT_BF16 || t==LIE_WEIGHT_F16 || t==LIE_WEIGHT_F32;
}
lie_status lie_qwen_dense_weight_bind(const lie_weight_index *idx,const char *stem,
                                      lie_qwen_dense_weight *out,lie_error *e) {
    if(!idx || !stem || !out || !*stem)return fail(e,LIE_INVALID,"Invalid dense weight binding request");
    char key[LIE_WEIGHT_NAME_LIMIT+1];
    if(!name(key,sizeof(key),stem,".weight"))return fail(e,LIE_INVALID,"Dense weight name is too long");
    size_t wi=lie_weight_index_find(idx,key);
    const lie_weight_info *w=lie_weight_index_at(idx,wi);
    if(!w || w->rank!=2 || !w->shape[0] || !w->shape[1] ||
       w->shape[0]>UINT32_MAX || w->shape[1]>UINT32_MAX)
        return fail(e,LIE_INVALID,"Expected a rank-2 dense weight");
    lie_qwen_dense_weight next={0};
    next.rows=(uint32_t)w->shape[0];next.columns=(uint32_t)w->shape[1];
    if(w->dtype==LIE_WEIGHT_F8_E4M3) {
        /* The pinned dense() checks block-FP8 metadata first. Only without
         * weight_scale_inv does it inspect weight_scale for MXFP8. */
        if(!name(key,sizeof(key),stem,".weight_scale_inv"))
            return fail(e,LIE_INVALID,"Dense scale name is too long");
        size_t si=lie_weight_index_find(idx,key);
        const lie_weight_info *s=lie_weight_index_at(idx,si);
        if(s) {
            uint32_t block_rows=next.rows/128+(next.rows%128!=0);
            if(next.columns%128 || s->rank!=2 || s->shape[0]!=block_rows ||
               s->shape[1]!=next.columns/128)
                return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 block scale geometry");
            next.kind=LIE_QWEN_DENSE_FP8_BLOCK;
            lie_status st=lie_weight_index_component(idx,si,&next.scale,e);if(st!=LIE_OK)return st;
        } else {
            if(!name(key,sizeof(key),stem,".weight_scale"))
                return fail(e,LIE_INVALID,"Dense scale name is too long");
            si=lie_weight_index_find(idx,key);s=lie_weight_index_at(idx,si);
            if(!s)return fail(e,LIE_INVALID,"Missing ModelOpt MXFP8 weight_scale");
            if(s->dtype!=LIE_WEIGHT_U8)
                return fail(e,LIE_INVALID,"FP8 with a per-tensor scale is unsupported by ModelOpt dense");
            if(s->rank!=2 || next.columns%64 || s->shape[0]!=next.rows ||
               s->shape[1]!=next.columns/32)
                return fail(e,LIE_INVALID,"Invalid ModelOpt MXFP8 scale geometry");
            next.kind=LIE_QWEN_DENSE_MXFP8;
            lie_status st=lie_weight_index_component(idx,si,&next.scale,e);if(st!=LIE_OK)return st;
        }
    } else if(plain(w->dtype))next.kind=LIE_QWEN_DENSE_PLAIN;
    else return fail(e,LIE_INVALID,"Unsupported unscaled dense weight type");
    lie_status st=lie_weight_index_component(idx,wi,&next.weight,e);if(st!=LIE_OK)return st;
    *out=next;return LIE_OK;
}

lie_status lie_qwen_dense_face_bind(const lie_weight_index *idx,const char *const *stems,
                                    uint32_t count,lie_qwen_dense_face *out,lie_error *e) {
    if(!idx || !stems || !out || !count || count>LIE_QWEN_DENSE_FACE_PART_LIMIT)
        return fail(e,LIE_INVALID,"Invalid dense face binding request");
    lie_qwen_dense_face next={0};
    int block=0,mx=0,plain_part=0;
    for(uint32_t i=0;i<count;++i) {
        lie_status st=lie_qwen_dense_weight_bind(idx,stems[i],&next.part[i],e);
        if(st!=LIE_OK)return st;
        const lie_qwen_dense_weight *p=&next.part[i];
        if(i && p->columns!=next.columns)return fail(e,LIE_INVALID,"Dense face inputs have different widths");
        if(!i)next.columns=p->columns;
        if(p->rows>UINT32_MAX-next.rows)return fail(e,LIE_RESOURCE_LIMIT,"Dense face row count overflows");
        next.rows+=p->rows;
        block|=p->kind==LIE_QWEN_DENSE_FP8_BLOCK;
        mx|=p->kind==LIE_QWEN_DENSE_MXFP8;
        plain_part|=p->kind==LIE_QWEN_DENSE_PLAIN;
        if(!next.runs || next.run[next.runs-1].kind!=p->kind) {
            next.run[next.runs]=(lie_qwen_dense_run){.kind=p->kind,.first=i};
            ++next.runs;
        }
        lie_qwen_dense_run *r=&next.run[next.runs-1];
        ++r->parts;r->rows+=p->rows;
    }
    if(mx && (block || plain_part))return fail(e,LIE_INVALID,"Dense face mixes MXFP8 with another storage type");
    next.parts=count;*out=next;return LIE_OK;
}
