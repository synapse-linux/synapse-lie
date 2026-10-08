/* SPDX-License-Identifier: MIT */
/* C17 original Engine GDN binding; unchanged original numerical kernels. */
#include "cuda_qwen_serial_resources_internal.h"
#include <stdio.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_cuda_span slice(lie_cuda_span v,uint64_t at,uint64_t n) {
    return v.data && at<=v.bytes && n<=v.bytes-at?(lie_cuda_span){(char *)v.data+at,n}:(lie_cuda_span){0};
}
static lie_status build(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket ticket,uint32_t layer,
    uint32_t rows,uint32_t replay,const lie_cuda_gdn_launch *launch,lie_cuda_gdn_args *a,lie_error *e) {
    TRY(lie_qwen_serial_resource_active(p,ticket,e));
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(p->weights);
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c)return fail(e,LIE_BACKEND_FAILED,"Original serial model configuration is unavailable");
    if(!launch || launch->device!=p->device || layer>=c->layers || c->layer_types[layer]!=LIE_QWEN_LINEAR ||
       !rows || rows>p->layout.max_rows || (replay?rows>p->chain_rows[layer]:p->chain_rows[layer]!=0))
        return fail(e,LIE_INVALID,"Invalid original serial GDN layer or replay prefix");
    uint32_t li=p->layout.state.state.linear_index[layer],nl=p->layout.state.state.linear_layers;
    const lie_cuda_qwen_slot_view *state=p->state_view.states;
    if(li>=nl || state->cur[li]>1)return fail(e,LIE_INVALID,"Original serial GDN State bank is invalid");
    uint64_t rec=(uint64_t)c->value_heads*128*128*4;
    *a=(lie_cuda_gdn_args){.abi_version=1,.struct_bytes=sizeof(*a),.mode=replay?LIE_GDN_REPLAY:LIE_GDN_DECODE,
        .rows=rows,.nk=c->key_heads,.nv=c->value_heads,.epsilon=(float)c->rms_epsilon,.launch=*launch,
        .stream=p->capture_stream?p->capture_stream:p->stream};
    a->buffers[LIE_GDN_STATE_IN]=slice(state->rec,((uint64_t)state->cur[li]*nl+li)*rec,rec);
    a->buffers[LIE_GDN_STATE_OUT]=slice(state->rec,((uint64_t)(1-state->cur[li])*nl+li)*rec,rec);
    a->buffers[LIE_GDN_K]=state->scratch[li][0];a->buffers[LIE_GDN_V]=state->scratch[li][1];
    a->buffers[LIE_GDN_G]=state->scratch[li][2];a->buffers[LIE_GDN_BETA]=state->scratch[li][3];
    if(!replay) {
        const lie_cuda_qwen_layer_weights *w=lie_cuda_qwen_weights_layer(p->weights,layer);
        const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(host,layer);
        if(!w || !h || !h->gdn)return fail(e,LIE_BACKEND_FAILED,"Original serial GDN weight loan is unavailable");
        const lie_qwen_gdn_weight_layout *g=&h->gdn_layout;
        const lie_cuda_qwen_buffers_view *b=p->buffer_views+LIE_QWB_DECODE;
        uint64_t channels=(uint64_t)(2*c->key_heads+c->value_heads)*128,pitch=(channels+(uint64_t)c->value_heads*128+2*c->value_heads)*2;
        a->buffers[LIE_GDN_PROJECTION]=slice(b->tensors[LIE_QWB_PROJ],(uint64_t)li*p->layout.max_rows*pitch,(uint64_t)rows*pitch);
        a->buffers[LIE_GDN_CONV_IN]=slice(state->conv,(uint64_t)li*3*channels*2,3*channels*2);
        a->buffers[LIE_GDN_CONV_WEIGHT]=lie_cuda_qwen_branch_parameter(&w->branch,0,g->conv_offset,channels*4*2);
        a->buffers[LIE_GDN_A_LOG]=lie_cuda_qwen_branch_parameter(&w->branch,1,g->a_log_offset,(uint64_t)c->value_heads*4);
        a->buffers[LIE_GDN_DT_BIAS]=lie_cuda_qwen_branch_parameter(&w->branch,2,g->dt_bias_offset,(uint64_t)c->value_heads*4);
        a->buffers[LIE_GDN_NORM]=lie_cuda_qwen_branch_parameter(&w->branch,3,g->norm_offset,128*2);
        a->buffers[LIE_GDN_OUTPUT]=slice(b->tensors[LIE_QWB_GOUT],0,(uint64_t)rows*c->value_heads*128*2);
        a->buffers[LIE_GDN_SUMS]=slice(b->tensors[LIE_QWB_GXS],0,(uint64_t)rows*c->value_heads*4*4);
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_gdn_chain(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket ticket,
    uint32_t layer,uint32_t rows,const lie_cuda_gdn_launch *launch,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_args a;TRY(build(p,ticket,layer,rows,0,launch,&a,e));
    if(p->chain_submissions==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial GDN submission counter exhausted");
    lie_status r=lie_cuda_gdn_serial_guard_enqueue(&a,guard,e);
    if(r!=LIE_OK){p->failed=1;return r;}
    p->chain_rows[layer]=rows;++p->chain_submissions;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_gdn_replay(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket ticket,
    uint32_t layer,uint32_t keep,const lie_cuda_gdn_launch *launch,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_args a;TRY(build(p,ticket,layer,keep,1,launch,&a,e));
    if(keep==p->chain_rows[layer])return LIE_OK; /* Original commit skips full-window replay. */
    if(p->replay_submissions==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial replay submission counter exhausted");
    lie_status r=lie_cuda_gdn_serial_guard_enqueue(&a,guard,e);
    if(r!=LIE_OK){p->failed=1;return r;}
    ++p->replay_submissions;return LIE_OK;
}
