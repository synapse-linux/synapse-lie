/* SPDX-License-Identifier: MIT */
#include "cuda_guard.h"
#include "cuda_deferred_internal.h"
#include "cuda_attn_layer_internal.h"
#include "cuda_attn_internal.h"
#include "cuda_attn_multi_internal.h"
#include "cuda_output_projection.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    return n && m && (uintptr_t)a.data<(uintptr_t)b.data+m && (uintptr_t)b.data<(uintptr_t)a.data+n;
}
static void storage_owners(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,lie_cuda_span p[3]) {
    p[0]=(lie_cuda_span){(void*)a,sizeof(*a)};p[1]=(lie_cuda_span){(void*)b,sizeof(*b)};
    p[2]=(lie_cuda_span){(void*)b->binding,sizeof(*b->binding)};
}
void lie_cuda_attn_layer_writebacks(const lie_cuda_attn_layer_args *a,lie_cuda_hc_writeback_args w[3]) {
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;
    w[0]=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(w[0]),.rows=h->rows,.dims=h->dims,.streams=h->streams,.stream=h->stream,
        .h=a->input,.hout=h->buffers[LIE_HC_H],.pss=h->buffers[LIE_HC_PSS]};
    w[1]=w[0];w[1].mode=1;w[1].h=w[0].hout;w[1].hout=m->buffers[LIE_HC_H];w[1].pss=m->buffers[LIE_HC_PSS];
    w[1].branch=a->attention.output.output;w[1].inject=h->buffers[LIE_HC_INJECT];
    lie_cuda_output_writeback(&a->attention.output,&w[1]);
    w[2]=w[0];w[2].mode=2;w[2].h=w[1].hout;w[2].hout=a->output;w[2].pss=a->output_pss;
    w[2].inject=m->buffers[LIE_HC_INJECT];w[2].slots=a->moe.plan.slots;w[2].y_f32=!a->moe.plan.prefill;w[2].y=a->moe.pair_output;w[2].weights=a->moe.weights;
}
/* Validated layer only. Canonical roles are shared with multi composition;
 * excluding attention operands by role keeps alias exceptions unambiguous. */
static lie_status collect(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_prompt_profile *profiles,int multi,uint32_t prefill_capacity,
    lie_cuda_span spans[103],uint64_t bytes[103],unsigned roles[103],unsigned *out_count,lie_error *e) {
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;
    const lie_cuda_attn_block_args *b=&a->attention;const lie_cuda_moe_args *v=&a->moe;
    lie_cuda_hc_sizes hs,ms;lie_cuda_moe_sizes vs;
    lie_cuda_hc_layout(h,&hs,NULL);lie_cuda_hc_layout(m,&ms,NULL);lie_cuda_moe_pairs_layout(v,&vs,NULL);
    lie_status s;
    lie_cuda_span as[46];uint64_t ab[46];unsigned count=0;
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { roles[count]=roles[count+1]=lie_cuda_deferred_role(i);spans[count]=h->buffers[i];bytes[count++]=hs.bytes[i];spans[count]=m->buffers[i];bytes[count++]=ms.bytes[i]; }
    if(prefill_capacity)lie_cuda_attn_prefill_storage_spans(b,prefill_capacity,as,ab);
    else lie_cuda_attn_block_spans(b,as,ab);
    for(unsigned i=0;i<46;++i) if(i!=35 && i!=39 && (!multi || i>=32)) { spans[count]=as[i];bytes[count++]=ab[i]; } /* Connected HC mixed/sums already present. */
    const lie_cuda_span extra[]={v->router,v->gate_up,v->down,v->logits,v->weights,v->act,v->pair_output,v->plan.picks,v->plan.members,v->plan.items,v->plan.counts,v->plan.rank,v->plan.hist,a->input,a->output,a->output_pss,a->status};
    const uint64_t n[]={vs.router,vs.gate_up,vs.down,vs.logits,vs.weights,vs.act,vs.pair_output,vs.plan.picks_bytes,vs.plan.members_bytes,vs.plan.items_bytes,vs.plan.counts_bytes,vs.plan.rank_bytes,vs.plan.hist_bytes,hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_H],hs.bytes[LIE_HC_PSS],4};
    _Static_assert(2*LIE_HC_BUFFER_COUNT+46-2+sizeof(extra)/sizeof(*extra)==97,"Canonical attention layer span count");
    for(unsigned i=0;i<17;++i) { if(i==13 || i==14)roles[count]=LIE_HC_H+1;else if(i==15)roles[count]=LIE_HC_PSS+1;spans[count]=extra[i];bytes[count++]=n[i]; }
    const lie_cuda_hc_args *hc_args[2]={h,m};
    for(unsigned i=0;i<2;++i) {
        lie_cuda_span tiled[3];uint64_t used[3];
        s=lie_cuda_hc_prompt_spans(hc_args[i],profiles?&profiles[i]:NULL,tiled,used,e);if(s!=LIE_OK)return s;
        for(unsigned j=0;j<3;++j) { spans[count]=tiled[j];bytes[count++]=used[j]; }
    }
    *out_count=count;return LIE_OK;
}
static lie_status validate(const lie_cuda_attn_layer_args *a,const lie_cuda_span *guard,const lie_cuda_hc_prompt_profile *profiles,int deferred,
    const lie_cuda_attn_multi_storage_binding *storage,uint32_t prefill_capacity,lie_error *e) {
    if (!a || a->abi_version!=LIE_CUDA_ATTN_LAYER_ABI || a->struct_bytes!=sizeof(*a)) return bad(e,"Invalid attention-layer ABI");
    const lie_cuda_hc_args *h=&a->attention_hc,*m=&a->mlp_hc;const lie_cuda_attn_block_args *b=&a->attention;const lie_cuda_moe_args *v=&a->moe;
    lie_cuda_hc_sizes hs,ms;lie_status s=lie_cuda_hc_validate(h,&hs,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_validate(m,&ms,e);if (s!=LIE_OK) return s;
    s=storage?lie_cuda_attn_block_multi_storage_validate(b,storage,guard?*guard:(lie_cuda_span){0},e):
        prefill_capacity?lie_cuda_attn_block_prefill_storage_validate(b,prefill_capacity,guard?*guard:(lie_cuda_span){0},e):lie_cuda_attn_block_validate(b,e);if (s!=LIE_OK) return s;
    lie_cuda_moe_sizes vs;s=lie_cuda_moe_pairs_validate(v,&vs,e);if (s!=LIE_OK) return s;
    if (!h->has_inject || !m->has_inject || h->rows!=m->rows || h->dims!=m->dims || h->streams!=m->streams || h->low!=m->low ||
        h->epsilon!=m->epsilon || h->epsilon!=b->prep.epsilon || h->prefill!=m->prefill || h->stream!=m->stream ||
        h->rows!=b->prep.rows || h->rows!=v->plan.rows || h->prefill!=b->input.mode ||
        h->stream!=b->prep.stream || h->stream!=v->plan.stream || h->dims!=b->input.k || b->input.input_stride!=h->dims ||
        h->dims!=v->dims || v->input_stride!=h->dims || b->input.x.data!=h->buffers[LIE_HC_MIXED].data ||
        b->input.sums.data!=h->buffers[LIE_HC_MIX_SUMS].data || v->x.data!=m->buffers[LIE_HC_MIXED].data)
        return bad(e,"Attention-layer geometry, streams or connections differ");
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);lie_cuda_hc_writeback_sizes ws;
    s=lie_cuda_hc_writeback_validate(&w[0],&ws,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_writeback_guard_validate(&w[1],b->status,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_guard_validate(m,b->status,e);if (s!=LIE_OK) return s;s=lie_cuda_moe_pairs_guard_validate(v,b->status,e);if (s!=LIE_OK) return s;
    lie_cuda_span fault={(char*)v->plan.counts.data+8,4};s=lie_cuda_hc_writeback_guard_validate(&w[2],fault,e);if (s!=LIE_OK) return s;
    uintptr_t flag=(uintptr_t)a->status.data;if (!flag || flag%4 || a->status.bytes<4 || flag>UINTPTR_MAX-4) return bad(e,"Invalid attention-layer status");
    /* 103 canonical roles plus the prefill HOST owner appended below. */
    lie_cuda_span spans[104];uint64_t bytes[104];unsigned roles[104]={0},count;
    s=collect(a,profiles,storage!=NULL,prefill_capacity,spans,bytes,roles,&count,e);if(s!=LIE_OK)return s;
    if(storage) {
        lie_cuda_span owners[3];storage_owners(a,storage,owners);
        for(unsigned i=0;i<3;++i) { roles[count]=0;spans[count]=owners[i];bytes[count++]=owners[i].bytes; }
    }
    if(prefill_capacity) { spans[count]=(lie_cuda_span){(void*)a,sizeof(*a)};bytes[count++]=sizeof(*a); }
    for(unsigned i=0;i<count;++i) for(unsigned j=0;j<i;++j) { uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(bytes[i] && bytes[j] && x<y+bytes[j] && y<x+bytes[i] &&
            !(deferred && lie_cuda_deferred_alias(roles[i],roles[j],spans[i],spans[j],bytes[i],bytes[j]))) return bad(e,"Attention-layer canonical spans overlap"); }
    return guard?lie_cuda_guard_spans(*guard,spans,bytes,count,e):LIE_OK;
}

lie_status lie_cuda_attn_layer_validate(const lie_cuda_attn_layer_args *a,lie_error *e) { return validate(a,NULL,NULL,0,NULL,0,e); }
lie_status lie_cuda_attn_layer_guard_validate(const lie_cuda_attn_layer_args *a,lie_cuda_span guard,lie_error *e) { return validate(a,&guard,NULL,0,NULL,0,e); }
lie_status lie_cuda_attn_layer_prompt_guard_validate(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_prompt_profile profiles[2],lie_cuda_span guard,lie_error *e) { return validate(a,&guard,profiles,0,NULL,0,e); }

lie_status lie_cuda_attn_layer_deferred_validate(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    lie_status s=validate(a,&guard,profiles,1,NULL,0,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);
    return lie_cuda_deferred_blocks(&a->attention_hc,&a->mlp_hc,a->input,a->output,a->output_pss,
        incoming,profiles,qualified,guard,a->attention.status,w,e);
}

lie_status lie_cuda_attn_layer_deferred_multi_validate(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,
    lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_layer_deferred_validate(a,incoming,profiles,qualified,guard,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_block_multi_validate(&a->attention,b,guard,e);if(st!=LIE_OK)return st;
    lie_cuda_span outer[103];uint64_t used[103];unsigned roles[103]={0},count;
    st=collect(a,profiles,1,0,outer,used,roles,&count,e);if(st!=LIE_OK)return st;
    outer[count]=guard;used[count++]=guard.data?4:0;
    lie_cuda_attn_multi_args m;lie_cuda_attn_block_multi_build(&a->attention,b,&m);
    st=lie_cuda_attn_multi_outer_validate(&m,(lie_cuda_span){(void*)b,sizeof(*b)},outer,used,count,e);if(st!=LIE_OK)return st;
    if(incoming) {
        lie_cuda_hc_writeback_args released=*incoming;if(released.mode==4)released.mode=3;
        lie_cuda_hc_writeback_sizes z;lie_cuda_hc_writeback_layout(&released,&z,NULL);
        const lie_cuda_span p[]={incoming->branch,incoming->inject,incoming->y,incoming->weights};
        const uint64_t n[]={z.branch,z.inject,z.y,z.weights};
        st=lie_cuda_attn_multi_retained_validate(&m,(lie_cuda_span){(void*)b,sizeof(*b)},p,n,4,e);
    }
    return st;
}

lie_status lie_cuda_attn_layer_deferred_multi_storage_validate(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,
    lie_cuda_span guard,lie_error *e) {
    if(!a || !b || (uintptr_t)a%_Alignof(lie_cuda_attn_layer_args) ||
       (incoming && (uintptr_t)incoming%_Alignof(lie_cuda_hc_writeback_args)))return bad(e,"Invalid storage layer or incoming alignment");
    lie_status st=validate(a,&guard,profiles,1,b,0,e);if(st!=LIE_OK)return st;
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);
    st=lie_cuda_deferred_blocks(&a->attention_hc,&a->mlp_hc,a->input,a->output,a->output_pss,
        incoming,profiles,qualified,guard,a->attention.status,w,e);if(st!=LIE_OK)return st;
    lie_cuda_span outer[103],owners[3];uint64_t used[103];unsigned roles[103]={0},count;
    st=collect(a,profiles,1,0,outer,used,roles,&count,e);if(st!=LIE_OK)return st;
    storage_owners(a,b,owners);
    outer[count]=guard;used[count++]=guard.data?4:0;
    for(unsigned i=0;i<2;++i) { outer[count]=owners[i];used[count++]=owners[i].bytes; }
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage s;lie_cuda_attn_block_multi_storage_build(&a->attention,b,&m,&s);
    st=lie_cuda_attn_multi_storage_outer_validate(&s,owners[2],outer,used,count,e);if(st!=LIE_OK)return st;
    if(incoming) {
        lie_cuda_hc_writeback_args released=*incoming;if(released.mode==4)released.mode=3;
        lie_cuda_hc_writeback_sizes z;lie_cuda_hc_writeback_layout(&released,&z,NULL);
        const lie_cuda_span p[]={incoming->branch,incoming->inject,incoming->y,incoming->weights,{(void*)incoming,sizeof(*incoming)}};
        const uint64_t n[]={z.branch,z.inject,z.y,z.weights,sizeof(*incoming)};
        for(unsigned i=0;i<3;++i)for(unsigned j=0;j<5;++j)if(overlap(owners[i],owners[i].bytes,p[j],n[j]))
            return bad(e,"Deferred incoming branch overlaps storage HOST owner");
        st=lie_cuda_attn_multi_storage_retained_validate(&s,owners[2],p,n,5,e);
    }
    return st;
}

lie_status lie_cuda_attn_layer_storage_pending_validate(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile *profiles,lie_cuda_span guard,lie_cuda_hc_writeback_args *pending,lie_error *e) {
    lie_cuda_span p={(void*)pending,sizeof(*pending)};
    if(!pending || (uintptr_t)pending%_Alignof(lie_cuda_hc_writeback_args) || (uintptr_t)pending>UINTPTR_MAX-sizeof(*pending))
        return bad(e,"Invalid storage layer pending HOST output");
    lie_cuda_span owners[3];storage_owners(a,b,owners);
    for(unsigned i=0;i<3;++i)if(overlap(p,p.bytes,owners[i],owners[i].bytes))return bad(e,"Pending output overlaps storage HOST owner");
    if(incoming && overlap(p,p.bytes,(lie_cuda_span){(void*)incoming,sizeof(*incoming)},sizeof(*incoming)))
        return bad(e,"Pending output overlaps immutable incoming descriptor");
    lie_cuda_span outer[103];uint64_t used[103];unsigned roles[103]={0},count;
    lie_status st=collect(a,profiles,1,0,outer,used,roles,&count,e);if(st!=LIE_OK)return st;
    outer[count]=guard;used[count++]=guard.data?4:0;
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage s;lie_cuda_attn_block_multi_storage_build(&a->attention,b,&m,&s);
    return lie_cuda_attn_multi_storage_outer_validate(&s,p,outer,used,count,e);
}

lie_status lie_cuda_attn_layer_deferred_prefill_storage_validate(const lie_cuda_attn_layer_args *a,uint32_t capacity,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    if(!a || !capacity || (uintptr_t)a%_Alignof(lie_cuda_attn_layer_args) ||
       (incoming && (uintptr_t)incoming%_Alignof(lie_cuda_hc_writeback_args)))return bad(e,"Invalid prefill storage layer, capacity or incoming alignment");
    lie_status st=validate(a,&guard,profiles,1,NULL,capacity,e);if(st!=LIE_OK)return st;
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);
    st=lie_cuda_deferred_blocks(&a->attention_hc,&a->mlp_hc,a->input,a->output,a->output_pss,
        incoming,profiles,qualified,guard,a->attention.status,w,e);if(st!=LIE_OK || !incoming)return st;
    lie_cuda_hc_writeback_args released=*incoming;if(released.mode==4)released.mode=3;
    lie_cuda_hc_writeback_sizes z;lie_cuda_hc_writeback_layout(&released,&z,NULL);
    const lie_cuda_span previous[]={incoming->branch,incoming->inject,incoming->y,incoming->weights,{(void*)incoming,sizeof(*incoming)}};
    const uint64_t used[]={z.branch,z.inject,z.y,z.weights,sizeof(*incoming)};
    lie_cuda_span spans[46];uint64_t sizes[46];lie_cuda_attn_prefill_storage_spans(&a->attention,capacity,spans,sizes);
    const unsigned retained[]={0,9,10,11,12,14,16};
    for(unsigned i=0;i<5;++i) {
        if(overlap(previous[i],used[i],(lie_cuda_span){(void*)a,sizeof(*a)},sizeof(*a)))return bad(e,"Prior branch overlaps prefill HOST owner");
        for(unsigned j=0;j<7;++j)if(overlap(previous[i],used[i],spans[retained[j]],sizes[retained[j]]))
            return bad(e,"Prior branch overlaps retained prefill position/cache loan");
    }
    return LIE_OK;
}

lie_status lie_cuda_attn_layer_prefill_pending_validate(const lie_cuda_attn_layer_args *a,uint32_t capacity,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile *profiles,lie_cuda_span guard,
    lie_cuda_hc_writeback_args *pending,lie_error *e) {
    if(!pending || (uintptr_t)pending%_Alignof(lie_cuda_hc_writeback_args) || (uintptr_t)pending>UINTPTR_MAX-sizeof(*pending))
        return bad(e,"Invalid prefill pending HOST output");
    lie_cuda_span output={(void*)pending,sizeof(*pending)};
    if(overlap(output,output.bytes,(lie_cuda_span){(void*)a,sizeof(*a)},sizeof(*a)) ||
       (incoming && overlap(output,output.bytes,(lie_cuda_span){(void*)incoming,sizeof(*incoming)},sizeof(*incoming))) || overlap(output,output.bytes,guard,guard.data?4:0))
        return bad(e,"Prefill pending output overlaps HOST metadata or guard");
    lie_cuda_span spans[103];uint64_t sizes[103];unsigned roles[103]={0},count;
    lie_status st=collect(a,profiles,0,capacity,spans,sizes,roles,&count,e);if(st!=LIE_OK)return st;
    for(unsigned i=0;i<count;++i)if(overlap(output,output.bytes,spans[i],sizes[i]))return bad(e,"Prefill pending output overlaps DEVICE loan");
    return LIE_OK;
}
