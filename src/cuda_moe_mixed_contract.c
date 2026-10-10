/* SPDX-License-Identifier: MIT */
/* Original joined-expert byte geometry only; never a CPU model forward. */
#include "cuda_moe_mixed_internal.h"
#include "lie/cuda_copy.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    return n && m && (uintptr_t)a.data<(uintptr_t)b.data+m && (uintptr_t)b.data<(uintptr_t)a.data+n;
}
static int host(const void *p,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;return at && !(at%alignment) && bytes<=UINTPTR_MAX-at;
}
static lie_cuda_hc_writeback_args pending(const lie_cuda_moe_mixed_args *a,const lie_cuda_moe_mixed_window *w,uint32_t rows,uint32_t first) {
    const lie_cuda_moe_args *m=a->joined;
    uint64_t y=(uint64_t)rows*m->plan.slots*m->dims*2,weights=(uint64_t)rows*m->plan.slots*4;
    return (lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_writeback_args),
        .rows=rows,.dims=m->dims,.streams=w->hc_streams,.mode=2,.slots=m->plan.slots,.stream=m->plan.stream,
        .h=w->residual,.hout=w->residual,.pss=w->pss,.inject=w->inject,
        .y={(char*)m->pair_output.data+(uint64_t)first*m->plan.slots*m->dims*2,y},
        .weights={(char*)m->weights.data+(uint64_t)first*m->plan.slots*4,weights}};
}
lie_status lie_cuda_moe_mixed_build(const lie_cuda_moe_mixed_args *a,lie_cuda_moe_mixed_result *out,lie_cuda_span *target,lie_error *e) {
    if(!host(a,sizeof(*a),_Alignof(lie_cuda_moe_mixed_args)) || !out || !target ||
       a->abi_version!=LIE_CUDA_MOE_MIXED_ABI || a->struct_bytes!=sizeof(*a) ||
       !host(a->joined,sizeof(*a->joined),_Alignof(lie_cuda_moe_args)))return bad(e,"Invalid mixed MoE ABI or metadata");
    const lie_cuda_moe_args *m=a->joined;lie_cuda_moe_sizes z;
    lie_status r=lie_cuda_moe_pairs_guard_validate(m,a->guard,e);if(r!=LIE_OK)return r;
    r=lie_cuda_moe_pairs_layout(m,&z,e);if(r!=LIE_OK)return r;
    if(!a->prefill_rows || !a->decode_rows || a->prefill_rows>m->plan.rows ||
       a->decode_rows!=m->plan.rows-a->prefill_rows || m->plan.prefill!=1 || m->input_stride!=m->dims ||
       a->decode.hc_streams!=a->prefill.hc_streams)return bad(e,"Mixed MoE requires exact prompt-plus-decode BF16 grouped rows");
    uint64_t copy_bytes=(uint64_t)a->decode_rows*m->dims*2;
    lie_cuda_span destination={(char*)m->x.data+(uint64_t)a->prefill_rows*m->dims*2,copy_bytes};
    r=lie_cuda_copy_guard_validate(a->decode_input,destination,copy_bytes,a->guard,m->plan.stream,e);if(r!=LIE_OK)return r;
    lie_cuda_moe_mixed_result result={.decode=pending(a,&a->decode,a->decode_rows,a->prefill_rows),
        .prefill=pending(a,&a->prefill,a->prefill_rows,0),.fault={(char*)m->plan.counts.data+8,4}};
    lie_cuda_hc_writeback_sizes ds,ps;
    r=lie_cuda_hc_writeback_guard_validate(&result.decode,result.fault,e);if(r!=LIE_OK)return r;
    r=lie_cuda_hc_writeback_guard_validate(&result.prefill,result.fault,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_layout(&result.decode,&ds,NULL);lie_cuda_hc_writeback_layout(&result.prefill,&ps,NULL);
    const lie_cuda_span workspace[]={m->x,m->router,m->gate_up,m->down,m->logits,m->weights,m->act,m->pair_output,
        m->plan.picks,m->plan.members,m->plan.items,m->plan.counts,m->plan.rank,m->plan.hist,a->guard};
    const uint64_t used[]={z.x,z.router,z.gate_up,z.down,z.logits,z.weights,z.act,z.pair_output,
        z.plan.picks_bytes,z.plan.members_bytes,z.plan.items_bytes,z.plan.counts_bytes,z.plan.rank_bytes,z.plan.hist_bytes,4};
    const lie_cuda_span windows[]={a->decode_input,a->decode.residual,a->decode.pss,a->decode.inject,
        a->prefill.residual,a->prefill.pss,a->prefill.inject};
    const uint64_t bytes[]={copy_bytes,ds.h,ds.pss,ds.inject,ps.h,ps.pss,ps.inject};
    for(unsigned i=0;i<7;++i) {
        for(unsigned j=0;j<15;++j)if(overlap(windows[i],bytes[i],workspace[j],used[j]))return bad(e,"Mixed MoE window overlaps joined workspace or guard");
        for(unsigned j=0;j<i;++j)if(overlap(windows[i],bytes[i],windows[j],bytes[j]))return bad(e,"Mixed MoE independent windows overlap");
    }
    *target=destination;*out=result;return LIE_OK;
}
lie_status lie_cuda_moe_mixed_validate(const lie_cuda_moe_mixed_args *a,lie_cuda_moe_mixed_result *out,lie_error *e) {
    if(!host(out,sizeof(*out),_Alignof(lie_cuda_moe_mixed_result)))return bad(e,"Invalid mixed MoE HOST output");
    lie_cuda_moe_mixed_result result;lie_cuda_span target;
    lie_status r=lie_cuda_moe_mixed_build(a,&result,&target,e);if(r!=LIE_OK)return r;
    lie_cuda_span p={(void*)out,sizeof(*out)};
    const lie_cuda_span metadata[]={{(void*)a,sizeof(*a)},{(void*)a->joined,sizeof(*a->joined)}};
    for(unsigned i=0;i<2;++i)if(overlap(p,p.bytes,metadata[i],metadata[i].bytes))return bad(e,"Mixed MoE output overlaps immutable metadata");
    lie_cuda_moe_sizes z;lie_cuda_moe_pairs_layout(a->joined,&z,NULL);
    const lie_cuda_moe_args *m=a->joined;
    const lie_cuda_span device[]={m->x,m->router,m->gate_up,m->down,m->logits,m->weights,m->act,m->pair_output,
        m->plan.picks,m->plan.members,m->plan.items,m->plan.counts,m->plan.rank,m->plan.hist,a->guard,
        a->decode_input,result.decode.h,result.decode.pss,result.decode.inject,result.prefill.h,result.prefill.pss,result.prefill.inject};
    const uint64_t used[]={z.x,z.router,z.gate_up,z.down,z.logits,z.weights,z.act,z.pair_output,
        z.plan.picks_bytes,z.plan.members_bytes,z.plan.items_bytes,z.plan.counts_bytes,z.plan.rank_bytes,z.plan.hist_bytes,4,
        (uint64_t)a->decode_rows*m->dims*2,(uint64_t)result.decode.rows*m->dims*a->decode.hc_streams*2,
        (uint64_t)result.decode.rows*m->dims/256*a->decode.hc_streams*4,(uint64_t)result.decode.rows*a->decode.hc_streams*2,
        (uint64_t)result.prefill.rows*m->dims*a->prefill.hc_streams*2,(uint64_t)result.prefill.rows*m->dims/256*a->prefill.hc_streams*4,(uint64_t)result.prefill.rows*a->prefill.hc_streams*2};
    for(unsigned i=0;i<22;++i) {
        for(unsigned j=0;j<2;++j)if(overlap(metadata[j],metadata[j].bytes,device[i],used[i]))
            return bad(e,"Mixed MoE immutable metadata overlaps a DEVICE loan");
        if(overlap(p,p.bytes,device[i],used[i]))return bad(e,"Mixed MoE HOST output overlaps a DEVICE loan");
    }
    return LIE_OK;
}
