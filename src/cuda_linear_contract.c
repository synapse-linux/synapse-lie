/* SPDX-License-Identifier: MIT */
#include "cuda_guard.h"
#include "cuda_deferred_internal.h"
#include "cuda_linear_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
void lie_cuda_linear_writebacks(const lie_cuda_linear_layer_args *a,lie_cuda_hc_writeback_args w[3]) {
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;
    w[0]=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(w[0]),.rows=h->rows,.dims=h->dims,.streams=h->streams,.stream=h->stream,
        .h=a->input,.hout=h->buffers[LIE_HC_H],.pss=h->buffers[LIE_HC_PSS]};
    w[1]=w[0];w[1].mode=1;w[1].h=w[0].hout;w[1].hout=m->buffers[LIE_HC_H];w[1].pss=m->buffers[LIE_HC_PSS];
    w[1].branch=a->gdn.output.output;w[1].inject=h->buffers[LIE_HC_INJECT];
    w[2]=w[0];w[2].mode=2;w[2].h=w[1].hout;w[2].hout=a->output;w[2].pss=a->output_pss;
    w[2].inject=m->buffers[LIE_HC_INJECT];w[2].slots=a->moe.plan.slots;w[2].y_f32=!a->moe.plan.prefill;w[2].y=a->moe.pair_output;w[2].weights=a->moe.weights;
}
static lie_status validate(const lie_cuda_linear_layer_args *a,const lie_cuda_span *guard,const lie_cuda_hc_prompt_profile *profiles,int deferred,lie_error *e) {
    if (!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a)) return bad(e,"Invalid linear-layer ABI");
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;const lie_cuda_gdn_block_args *g=&a->gdn;const lie_cuda_moe_args *v=&a->moe;
    lie_cuda_hc_sizes hs,ms;lie_status s=lie_cuda_hc_validate(h,&hs,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_validate(m,&ms,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_block_validate(g,e);if (s!=LIE_OK) return s;
    lie_cuda_moe_sizes vs;s=lie_cuda_moe_pairs_validate(v,&vs,e);if (s!=LIE_OK) return s;
    if (!h->has_inject || !m->has_inject || h->rows!=m->rows || h->dims!=m->dims || h->streams!=m->streams || h->low!=m->low ||
        h->epsilon!=m->epsilon || h->epsilon!=g->gdn.epsilon || h->prefill!=m->prefill || h->stream!=m->stream ||
        h->rows!=g->gdn.rows || h->rows!=v->plan.rows || h->prefill!=g->gdn.mode ||
        h->stream!=g->gdn.stream || h->stream!=v->plan.stream || h->dims!=g->input.k || g->input.input_stride!=h->dims ||
        h->dims!=v->dims || v->input_stride!=h->dims || g->gdn.launch.device!=v->launch.device ||
        g->input.x.data!=h->buffers[LIE_HC_MIXED].data || g->input.sums.data!=h->buffers[LIE_HC_MIX_SUMS].data ||
        v->x.data!=m->buffers[LIE_HC_MIXED].data)
        return bad(e,"Linear-layer geometry, streams, devices or connected buffers differ");
    lie_cuda_hc_writeback_args wb[3];lie_cuda_linear_writebacks(a,wb);lie_cuda_hc_writeback_sizes ws;
    for (unsigned i=0;i<3;++i) { s=lie_cuda_hc_writeback_validate(&wb[i],&ws,e);if (s!=LIE_OK) return s; }
    uintptr_t status=(uintptr_t)a->status.data;
    if (!status || status%4 || a->status.bytes<4 || status>UINTPTR_MAX-4) return bad(e,"Invalid linear-layer status span");
    lie_cuda_gdn_sizes gs;lie_cuda_gdn_layout(&g->gdn,&gs,e);
    lie_cuda_qmm_sizes qi,qo;lie_cuda_qmm_plan(&g->input,&qi,e);lie_cuda_qmm_plan(&g->output,&qo,e);
    enum { COUNT=2*LIE_HC_BUFFER_COUNT+LIE_GDN_BUFFER_COUNT+24+6 };
    lie_cuda_span spans[COUNT];uint64_t bytes[COUNT];unsigned roles[COUNT]={0};unsigned count=0;
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { roles[count]=roles[count+1]=lie_cuda_deferred_role(i);spans[count]=h->buffers[i];bytes[count++]=hs.bytes[i];spans[count]=m->buffers[i];bytes[count++]=ms.bytes[i]; }
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) { spans[count]=g->gdn.buffers[i];bytes[count++]=gs.bytes[i]; }
    const lie_cuda_span extra[]={g->input.words,g->input.scales,g->input.biases,g->output.words,g->output.scales,g->output.biases,g->output.output,
        v->router,v->gate_up,v->down,v->logits,v->weights,v->act,v->pair_output,v->plan.picks,v->plan.members,v->plan.items,v->plan.counts,v->plan.rank,v->plan.hist,
        a->input,a->output,a->output_pss,a->status};
    const uint64_t sizes[]={qi.words_bytes,qi.parameter_bytes,qi.parameter_bytes,qo.words_bytes,qo.parameter_bytes,qo.parameter_bytes,qo.output_bytes,
        vs.router,vs.gate_up,vs.down,vs.logits,vs.weights,vs.act,vs.pair_output,vs.plan.picks_bytes,vs.plan.members_bytes,vs.plan.items_bytes,vs.plan.counts_bytes,vs.plan.rank_bytes,vs.plan.hist_bytes,
        hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_PSS],4};
    _Static_assert(sizeof(extra)/sizeof(*extra)==24,"Canonical linear-layer span count");
    for (unsigned i=0;i<24;++i) { if(i==20 || i==21)roles[count]=LIE_HC_H+1;else if(i==22)roles[count]=LIE_HC_PSS+1;spans[count]=extra[i];bytes[count++]=sizes[i]; }
    const lie_cuda_hc_args *hc_args[2]={h,m};
    for(unsigned i=0;i<2;++i) {
        lie_cuda_span tiled[3];uint64_t used[3];
        s=lie_cuda_hc_prompt_spans(hc_args[i],profiles?&profiles[i]:NULL,tiled,used,e);if(s!=LIE_OK)return s;
        for(unsigned j=0;j<3;++j) { spans[count]=tiled[j];bytes[count++]=used[j]; }
    }
    for (unsigned i=0;i<count;++i) for (unsigned j=0;j<i;++j) {
        uintptr_t p=(uintptr_t)spans[i].data,q=(uintptr_t)spans[j].data;
        if (bytes[i] && bytes[j] && p<q+bytes[j] && q<p+bytes[i] &&
            !(deferred && lie_cuda_deferred_alias(roles[i],roles[j],spans[i],spans[j],bytes[i],bytes[j]))) return bad(e,"Linear-layer canonical buffers overlap");
    }
    return guard?lie_cuda_guard_spans(*guard,spans,bytes,count,e):LIE_OK;
}

lie_status lie_cuda_linear_layer_validate(const lie_cuda_linear_layer_args *a,lie_error *e) { return validate(a,NULL,NULL,0,e); }
lie_status lie_cuda_linear_layer_guard_validate(const lie_cuda_linear_layer_args *a,lie_cuda_span guard,lie_error *e) { return validate(a,&guard,NULL,0,e); }
lie_status lie_cuda_linear_layer_prompt_guard_validate(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_prompt_profile profiles[2],lie_cuda_span guard,lie_error *e) { return validate(a,&guard,profiles,0,e); }

lie_status lie_cuda_linear_layer_deferred_validate(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    lie_status s=validate(a,&guard,profiles,1,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);
    return lie_cuda_deferred_blocks(&a->attention_hc,&a->mlp_hc,a->input,a->output,a->output_pss,
        incoming,profiles,qualified,guard,guard,w,e);
}
