/* SPDX-License-Identifier: MIT */
#include "cuda_linear_cycle_internal.h"
#include "cuda_deferred_internal.h"
#include "cuda_guard.h"
#include "cuda_output_projection.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
void lie_cuda_linear_cycle_writebacks(const lie_cuda_linear_cycle_args *a,lie_cuda_hc_writeback_args w[3]) {
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;
    w[0]=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(*w),.rows=h->rows,.dims=h->dims,.streams=h->streams,.stream=h->stream,
        .h=a->input,.hout=h->buffers[LIE_HC_H],.pss=h->buffers[LIE_HC_PSS]};
    w[1]=w[0];w[1].mode=1;w[1].h=w[0].hout;w[1].hout=m->buffers[LIE_HC_H];w[1].pss=m->buffers[LIE_HC_PSS];
    w[1].branch=a->output_projection.output;w[1].inject=h->buffers[LIE_HC_INJECT];
    lie_cuda_output_writeback(&a->output_projection,&w[1]);
    w[2]=w[0];w[2].mode=2;w[2].h=w[1].hout;w[2].hout=a->output;w[2].pss=a->output_pss;
    w[2].inject=m->buffers[LIE_HC_INJECT];w[2].slots=a->moe.plan.slots;w[2].y_f32=!a->moe.plan.prefill;w[2].y=a->moe.pair_output;w[2].weights=a->moe.weights;
}
lie_status lie_cuda_linear_cycle_validate(const lie_cuda_linear_cycle_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a))return bad(e,"Invalid original linear-cycle ABI");
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;
    const lie_cuda_qmm_args *p=&a->projection,*out=&a->output_projection;
    const lie_cuda_gdn_round_args *r=&a->round;const lie_cuda_moe_args *v=&a->moe;
    lie_cuda_hc_sizes hs,ms;lie_cuda_qmm_sizes ps,os;lie_cuda_moe_sizes vs;
#define CHECK(x) do {lie_status s_=(x);if(s_!=LIE_OK)return s_;} while(0)
    CHECK(lie_cuda_hc_validate(h,&hs,e));CHECK(lie_cuda_hc_validate(m,&ms,e));
    CHECK(lie_cuda_qmm_validate(p,&ps,e));CHECK(lie_cuda_output_validate(out,&os,e));
    uint32_t factory_y=!r->tree.buffers[LIE_GDN_TREE_Y].data && !r->tree.buffers[LIE_GDN_TREE_Y].bytes;
    CHECK(factory_y?lie_cuda_gdn_round_factory_guard_validate(r,guard,e):lie_cuda_gdn_round_guard_validate(r,guard,e));
    CHECK(lie_cuda_moe_pairs_validate(v,&vs,e));
    uint32_t pw=(2u*r->front.nk+2u*r->front.nv)*128u+2u*r->front.nv;
    if(!h->has_inject || !m->has_inject || h->prefill || m->prefill ||
       h->rows!=m->rows || h->dims!=m->dims || h->streams!=m->streams || h->low!=m->low || h->epsilon!=m->epsilon ||
       h->epsilon!=r->back.epsilon || h->rows!=r->front.rows || h->rows!=v->plan.rows || h->stream!=m->stream ||
       h->stream!=r->front.stream || h->stream!=v->plan.stream || h->stream!=p->stream || h->stream!=out->stream ||
       p->mode || out->mode || p->output_f32 || p->tile || out->tile ||
       p->m!=h->rows || out->m!=h->rows || p->n!=pw || p->k!=h->dims || p->input_stride!=h->dims ||
       out->n!=h->dims || out->k!=r->front.nv*128u || out->input_stride!=out->k || h->dims!=v->dims || v->input_stride!=h->dims ||
       v->launch.device!=r->front.launch.device || p->x.data!=h->buffers[LIE_HC_MIXED].data ||
       p->sums.data!=h->buffers[LIE_HC_MIX_SUMS].data || p->output.data!=r->front.buffers[LIE_GDN_IO_P].data ||
       out->x.data!=r->back.buffers[LIE_GDN_IO_OUT].data || out->sums.data!=r->back.buffers[LIE_GDN_IO_XS].data ||
       v->x.data!=m->buffers[LIE_HC_MIXED].data || v->output.data || v->output.bytes)
        return bad(e,"Original linear-cycle geometry or producer/consumer binding differs");
    uintptr_t at=(uintptr_t)a->status.data;
    if(!at || at%4 || a->status.bytes!=4 || at>UINTPTR_MAX-4)return bad(e,"Invalid original linear-cycle status");
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_cycle_writebacks(a,w);
    lie_cuda_hc_writeback_sizes ws;
    for(unsigned i=0;i<3;++i)CHECK(lie_cuda_hc_writeback_validate(&w[i],&ws,e));
    enum {MAX=2*LIE_HC_BUFFER_COUNT+30};lie_cuda_span spans[MAX];uint64_t bytes[MAX];unsigned roles[MAX]={0},count=0;
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) {
        roles[count]=roles[count+1]=lie_cuda_deferred_role(i);
        spans[count]=h->buffers[i];bytes[count++]=hs.bytes[i];spans[count]=m->buffers[i];bytes[count++]=ms.bytes[i];
    }
    const lie_cuda_span extra[]={p->words,p->scales,p->biases,out->words,out->scales,out->biases,out->output,
        v->router,v->gate_up,v->down,v->logits,v->weights,v->act,v->pair_output,v->plan.picks,v->plan.members,v->plan.items,v->plan.counts,v->plan.rank,v->plan.hist,
        a->input,a->output,a->output_pss,a->status};
    const uint64_t extents[]={ps.words_bytes,ps.parameter_bytes,ps.parameter_bytes,os.words_bytes,os.parameter_bytes,os.parameter_bytes,os.output_bytes,
        vs.router,vs.gate_up,vs.down,vs.logits,vs.weights,vs.act,vs.pair_output,vs.plan.picks_bytes,vs.plan.members_bytes,vs.plan.items_bytes,vs.plan.counts_bytes,vs.plan.rank_bytes,vs.plan.hist_bytes,
        hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_PSS],4};
    for(unsigned i=0;i<24;++i){if(i==20 || i==21)roles[count]=LIE_HC_H+1;else if(i==22)roles[count]=LIE_HC_PSS+1;spans[count]=extra[i];bytes[count++]=extents[i];}
    const lie_cuda_hc_args *hc_args[]={h,m};
    for(unsigned i=0;i<2;++i) {
        lie_cuda_span tiled[3];uint64_t used[3];CHECK(lie_cuda_hc_prompt_spans(hc_args[i],profiles?&profiles[i]:NULL,tiled,used,e));
        for(unsigned j=0;j<3;++j){spans[count]=tiled[j];bytes[count++]=used[j];}
    }
    for(unsigned i=0;i<count;++i)for(unsigned j=0;j<i;++j) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(bytes[i] && bytes[j] && x<y+bytes[j] && y<x+bytes[i] &&
           !lie_cuda_deferred_alias(roles[i],roles[j],spans[i],spans[j],bytes[i],bytes[j]))return bad(e,"Original linear-cycle outer operands overlap");
    }
    CHECK(lie_cuda_guard_spans(guard,spans,bytes,count,e));
    lie_cuda_gdn_io_sizes fs,bs;lie_cuda_gdn_tree_sizes ts;
    CHECK(lie_cuda_gdn_io_layout(&r->front,&fs,e));CHECK(lie_cuda_gdn_io_layout(&r->back,&bs,e));CHECK(lie_cuda_gdn_tree_layout(&r->tree,&ts,e));
    if(factory_y)bs.bytes[LIE_GDN_IO_Y]=ts.bytes[LIE_GDN_TREE_Y]=0;
    const lie_cuda_span *cs=r->front.conv_loans.data,*rs=r->tree.state_loans.data;
    /* Internal front/tree/back aliases are governed by their real contracts.
     * Every actual numerical/state/HOST loan must be disjoint from outer
     * HC/QMM weights/MoE/residual/status; no invented candidate descriptors. */
    for(unsigned i=0;i<count;++i)if(bytes[i]) {
        lie_cuda_span numerical[2*LIE_GDN_IO_BUFFER_COUNT+LIE_GDN_TREE_BUFFER_COUNT+4];
        uint64_t used[sizeof(numerical)/sizeof(*numerical)];unsigned n=0;
        for(unsigned j=0;j<LIE_GDN_IO_BUFFER_COUNT;++j){numerical[n]=r->front.buffers[j];used[n++]=fs.bytes[j];numerical[n]=r->back.buffers[j];used[n++]=bs.bytes[j];}
        for(unsigned j=0;j<LIE_GDN_TREE_BUFFER_COUNT;++j){numerical[n]=r->tree.buffers[j];used[n++]=ts.bytes[j];}
        numerical[n]=r->front.conv_loans;used[n++]=(uint64_t)r->front.streams*sizeof(*cs);
        numerical[n]=r->tree.state_loans;used[n++]=(uint64_t)r->front.streams*sizeof(*rs);
        uintptr_t x=(uintptr_t)spans[i].data;
        for(unsigned j=0;j<n;++j){uintptr_t y=(uintptr_t)numerical[j].data;if(used[j] && x<y+used[j] && y<x+bytes[i])return bad(e,"Original linear-cycle outer operand overlaps retained GDN loan");}
        for(uint32_t j=0;j<r->front.streams;++j) {
            uintptr_t conv=(uintptr_t)cs[j].data,state=(uintptr_t)rs[j].data;
            if((fs.conv_bytes && x<conv+fs.conv_bytes && conv<x+bytes[i]) ||
               (ts.state_bytes && x<state+ts.state_bytes && state<x+bytes[i]))
                return bad(e,"Original linear-cycle outer operand overlaps a cohort state loan");
        }
    }
    CHECK(lie_cuda_deferred_blocks(h,m,a->input,a->output,a->output_pss,incoming,profiles,qualified,guard,guard,w,e));
    if(incoming) {
        lie_cuda_hc_writeback_args released=*incoming;if(released.mode==4)released.mode=3;
        lie_cuda_hc_writeback_sizes z;CHECK(lie_cuda_hc_writeback_layout(&released,&z,e));
        const lie_cuda_span retained[]={incoming->branch,incoming->inject,incoming->y,incoming->weights,{(void*)incoming,sizeof(*incoming)}};
        const uint64_t used[]={z.branch,z.inject,z.y,z.weights,sizeof(*incoming)};
        for(unsigned i=0;i<5;++i)if(used[i]) {
            uintptr_t x=(uintptr_t)retained[i].data;
            const lie_cuda_span metadata[]={r->front.conv_loans,r->tree.state_loans};
            for(unsigned j=0;j<2;++j) {
                uintptr_t y=(uintptr_t)metadata[j].data;
                if(x<y+metadata[j].bytes && y<x+used[i])return bad(e,"Incoming branch overlaps retained cohort HOST loans");
            }
            for(uint32_t j=0;j<r->front.streams;++j) {
                uintptr_t conv=(uintptr_t)cs[j].data,state=(uintptr_t)rs[j].data;
                if((fs.conv_bytes && x<conv+fs.conv_bytes && conv<x+used[i]) ||
                   (ts.state_bytes && x<state+ts.state_bytes && state<x+used[i]))
                    return bad(e,"Incoming branch overlaps retained cohort state");
            }
        }
    }
    return LIE_OK;
#undef CHECK
}
