/* SPDX-License-Identifier: MIT */
/* Qwen tensor naming/shape facts from the independently audited checkpoint.
 * C17 view ownership and bounded reads are first-party; see provenance. */
#include "lie/qwen_moe_weights.h"
#include "lie/qwen_weight_sources.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_moe_weights {
    const lie_weight_index *index;
    lie_affine4 **matrix,*shared_gate;
    size_t router;
    lie_qwen_moe_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return s; }
void lie_qwen_moe_weights_close(lie_qwen_moe_weights **p) {
    if (p && *p) {
        lie_qwen_moe_weights *w=*p;
        if (w->matrix) for (unsigned i=0;i<w->layout.experts*3;++i) lie_affine4_close(&w->matrix[i]);
        free(w->matrix);lie_affine4_close(&w->shared_gate);free(w);*p=NULL;
    }
}
lie_status lie_qwen_moe_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,const char *stem,lie_qwen_moe_weights **out,lie_error *e) {
    if (!idx || !c || !stem || !*stem || strlen(stem)>LIE_WEIGHT_NAME_LIMIT-40 || !out || *out ||
        !c->experts || c->experts>1023 || !c->top_k || c->top_k>32 || c->top_k>c->experts ||
        !c->hidden || c->hidden>1048576 || c->hidden%32 || !c->moe_width || c->moe_width>1048576 || c->moe_width%32 ||
        c->shared_width!=c->moe_width || c->bits!=4 || c->group_size!=32)
        return fail(e,LIE_INVALID,"Unsupported Qwen MoE weight geometry or handle");
    lie_qwen_moe_weights *w=calloc(1,sizeof(*w));if (!w) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate MoE weight binding");
    w->index=idx;w->layout.experts=c->experts+1;w->layout.dims=c->hidden;w->layout.width=c->moe_width;lie_status s=LIE_OK;
    w->matrix=calloc((size_t)w->layout.experts*3,sizeof(*w->matrix));if (!w->matrix) { s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate MoE plane bindings");goto error; }
    char name[LIE_WEIGHT_NAME_LIMIT+1],key[LIE_WEIGHT_NAME_LIMIT+1];const char *parts[]={"gate","up","down"};
    for (unsigned shared=0;shared<2;++shared) for (unsigned mat=0;mat<3;++mat) {
        snprintf(name,sizeof(name),"%s.%s.%s_proj",stem,shared?"shared_expert":"switch_mlp",parts[mat]);
        int written=snprintf(key,sizeof(key),"%s.weight",name);if (written<0 || (size_t)written>=sizeof(key)) { s=fail(e,LIE_INVALID,"MoE tensor name too long");goto error; }
        const lie_weight_info *info=lie_weight_index_at(idx,lie_weight_index_find(idx,key));
        if (!info || info->rank!=(shared?2u:3u) || (!shared && info->shape[0]!=c->experts)) { s=fail(e,LIE_INVALID,"Unexpected routed/shared MoE tensor rank or count");goto error; }
        unsigned first=shared?c->experts:0,last=shared?c->experts+1:c->experts;
        for (unsigned expert=first;expert<last;++expert) {
            lie_affine4 **v=&w->matrix[expert*3+mat];s=lie_weight_index_affine4_plane(idx,name,shared?0:expert,v,e);if (s!=LIE_OK) goto error;
            if (lie_affine4_rows(*v)!=(mat==2?c->hidden:c->moe_width) || lie_affine4_columns(*v)!=(mat==2?c->moe_width:c->hidden)) { s=fail(e,LIE_INVALID,"Qwen MoE plane shape differs from configuration");goto error; }
        }
    }
    snprintf(name,sizeof(name),"%s.gate.weight",stem);w->router=lie_weight_index_find(idx,name);const lie_weight_info *router=lie_weight_index_at(idx,w->router);
    if (!router || router->dtype!=LIE_WEIGHT_BF16 || router->rank!=2 || router->shape[0]!=c->experts || router->shape[1]!=c->hidden) { s=fail(e,LIE_INVALID,"Expected Qwen BF16 router matrix");goto error; }
    snprintf(name,sizeof(name),"%s.shared_expert_gate",stem);s=lie_weight_index_affine4(idx,name,&w->shared_gate,e);if (s!=LIE_OK) goto error;
    if (lie_affine4_rows(w->shared_gate)!=1 || lie_affine4_columns(w->shared_gate)!=c->hidden) { s=fail(e,LIE_INVALID,"Unexpected shared-expert gate shape");goto error; }
    s=lie_affine4_plan(c->moe_width,c->hidden,0,&w->layout.gate_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hidden,c->moe_width,0,&w->layout.down_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(1,c->hidden,0,&w->layout.shared_gate_raw,e);if (s!=LIE_OK) goto error;
    s=lie_expert4_bytes(c->moe_width,c->hidden,2,&w->layout.gate_up_expert_bytes,e);if (s!=LIE_OK) goto error;
    s=lie_expert4_bytes(c->hidden,c->moe_width,1,&w->layout.down_expert_bytes,e);if (s!=LIE_OK) goto error;
    w->layout.router_source_bytes=(size_t)c->experts*c->hidden*2;w->layout.router_bytes=(size_t)w->layout.experts*c->hidden*2;
    w->layout.payload_bytes=(uint64_t)w->layout.experts*((uint64_t)w->layout.gate_raw.bytes*2+w->layout.down_raw.bytes)+w->layout.router_source_bytes+w->layout.shared_gate_raw.bytes;
    *out=w;return LIE_OK;
error:lie_qwen_moe_weights_close(&w);return s;
}
lie_status lie_qwen_moe_weights_sources(const lie_qwen_moe_weights *w,lie_qwen_moe_sources *out,lie_error *e) {
    if(!w || !out || w->layout.experts<2)return fail(e,LIE_INVALID,"Invalid MoE source view request");
    lie_qwen_moe_sources v={.shared_gate=w->shared_gate,.routed_experts=w->layout.experts-1};
    for(unsigned i=0;i<3;++i) { v.routed[i]=w->matrix[i];v.shared[i]=w->matrix[(w->layout.experts-1)*3+i]; }
    lie_status s=lie_weight_index_component(w->index,w->router,&v.router,e);if(s!=LIE_OK)return s;
    *out=v;return LIE_OK;
}
lie_status lie_qwen_moe_weights_layout(const lie_qwen_moe_weights *w,lie_qwen_moe_weight_layout *out,lie_error *e) {
    if (!w || !out) return fail(e,LIE_INVALID,"Invalid MoE weight layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_moe_weights_expert(const lie_qwen_moe_weights *w,uint32_t expert,unsigned mat,void *out,size_t bytes,lie_error *e) {
    if (!w || expert>=w->layout.experts || mat>2) return fail(e,LIE_INVALID,"Invalid MoE expert matrix selection");
    const lie_affine4 *view=w->matrix[expert*3+mat];return lie_affine4_stack_read(&view,1,out,bytes,e);
}
lie_status lie_qwen_moe_weights_router(const lie_qwen_moe_weights *w,void *out,size_t bytes,lie_error *e) {
    if (!w || !out || w->layout.router_source_bytes>UINTPTR_MAX-(uintptr_t)out) return fail(e,LIE_INVALID,"Invalid MoE router staging buffer");
    if (bytes<w->layout.router_source_bytes) return fail(e,LIE_BUFFER_SMALL,"MoE router staging buffer is too small");
    return lie_weight_index_read(w->index,w->router,0,out,w->layout.router_source_bytes,e);
}
lie_status lie_qwen_moe_weights_shared_gate(const lie_qwen_moe_weights *w,void *out,size_t bytes,lie_error *e) {
    if (!w) return fail(e,LIE_INVALID,"Invalid shared-gate weight binding");
    const lie_affine4 *view=w->shared_gate;return lie_affine4_stack_read(&view,1,out,bytes,e);
}
