/* SPDX-License-Identifier: MIT */
#include "lie/cuda_moe.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_moe_layout(const lie_cuda_moe_args *a,lie_cuda_moe_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_MOE_ABI || a->struct_bytes!=sizeof(*a) ||
        !a->dims || !a->width || a->dims%32 || a->width%32 || a->dims>1048576 || a->width>1048576 ||
        a->input_stride<a->dims || a->input_stride>INT_MAX || a->input_stride%8 ||
        a->plan.slots<2 || a->plan.slots>33 || a->plan.experts<2 || a->plan.rows>1048576 ||
        a->plan.route_tile == LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE ||
        !isfinite(a->limit) || a->limit<0)
        return bad(e,"Invalid MoE ABI, dimensions, top-k or clip");
    lie_cuda_expert_plan_sizes p;lie_status status=lie_cuda_expert_plan_layout(&a->plan,&p,e);
    if (status!=LIE_OK) return status;
    uint64_t rows=a->plan.rows,experts=a->plan.experts,d=a->dims,w=a->width;
    *s=(lie_cuda_moe_sizes){p,((rows-1)*a->input_stride+d)*2,experts*d*2,
        experts*(d/32)*(w/32)*1280,experts*(d/32)*(w/32)*640,rows*experts*4,
        (uint64_t)p.pairs*4,(uint64_t)p.pairs*w*2,(uint64_t)p.pairs*d*(a->plan.prefill?2:4),rows*d*2};
    return LIE_OK;
}
lie_status lie_cuda_moe_pairs_layout(const lie_cuda_moe_args *a,lie_cuda_moe_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_moe_layout(a,s,e);if (status==LIE_OK) s->output=0;return status;
}
static lie_status validate(const lie_cuda_moe_args *a,lie_cuda_moe_sizes *s,int pairs,lie_error *e) {
    lie_status status=lie_cuda_moe_layout(a,s,e);if (status!=LIE_OK) return status;
    if (pairs) {
        if (a->output.data || a->output.bytes) return bad(e,"Deferred MoE output must be zero");
        s->output=0;
    }
    lie_cuda_expert_args gate={.plan=a->plan,.launch=a->launch,.k=a->dims,.n=a->width,
        .input_stride=a->input_stride,.epilogue=2,.limit=a->limit,.x=a->x,.weights=a->gate_up,.output=a->act};
    lie_cuda_expert_sizes sizes;status=lie_cuda_expert_validate(&gate,&sizes,e);if (status!=LIE_OK) return status;
    gate.k=a->width;gate.n=a->dims;gate.input_stride=a->width;gate.epilogue=a->plan.prefill?3:0;gate.limit=0;
    gate.x=a->act;gate.weights=a->down;gate.output=a->pair_output;
    status=lie_cuda_expert_validate(&gate,&sizes,e);if (status!=LIE_OK) return status;
    const lie_cuda_span spans[]={a->x,a->router,a->gate_up,a->down,a->logits,a->weights,a->act,a->pair_output,a->output,
        a->plan.picks,a->plan.members,a->plan.items,a->plan.counts,a->plan.rank,a->plan.hist};
    const uint64_t bytes[]={s->x,s->router,s->gate_up,s->down,s->logits,s->weights,s->act,s->pair_output,s->output,
        s->plan.picks_bytes,s->plan.members_bytes,s->plan.items_bytes,s->plan.counts_bytes,s->plan.rank_bytes,s->plan.hist_bytes};
    for (unsigned i=0;i<sizeof(spans)/sizeof(*spans);++i) {
        uintptr_t p=(uintptr_t)spans[i].data;unsigned align=i<4?16:4;
        if (bytes[i] && (!p || p%align || bytes[i]>spans[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-p))
            return bad(e,"Invalid MoE buffer capacity or alignment");
        if (!bytes[i]) continue;
        for (unsigned j=0;j<i;++j) {
            uintptr_t q=(uintptr_t)spans[j].data;
            if (bytes[j] && p<q+bytes[j] && q<p+bytes[i]) return bad(e,"MoE buffers overlap");
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_moe_validate(const lie_cuda_moe_args *a,lie_cuda_moe_sizes *s,lie_error *e) { return validate(a,s,0,e); }
lie_status lie_cuda_moe_pairs_validate(const lie_cuda_moe_args *a,lie_cuda_moe_sizes *s,lie_error *e) { return validate(a,s,1,e); }

lie_status lie_cuda_moe_pairs_guard_validate(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_moe_sizes s;lie_status st=lie_cuda_moe_pairs_validate(a,&s,e);if (st!=LIE_OK) return st;
    uintptr_t g=(uintptr_t)guard.data;if (!g || g%4 || guard.bytes<4 || g>UINTPTR_MAX-4) return bad(e,"Invalid MoE upstream guard");
    const lie_cuda_span p[]={a->x,a->router,a->gate_up,a->down,a->logits,a->weights,a->act,a->pair_output,a->plan.picks,a->plan.members,a->plan.items,a->plan.counts,a->plan.rank,a->plan.hist};
    const uint64_t n[]={s.x,s.router,s.gate_up,s.down,s.logits,s.weights,s.act,s.pair_output,s.plan.picks_bytes,s.plan.members_bytes,s.plan.items_bytes,s.plan.counts_bytes,s.plan.rank_bytes,s.plan.hist_bytes};
    for (unsigned i=0;i<14;++i) { uintptr_t x=(uintptr_t)p[i].data;if(n[i] && g<x+n[i] && x<g+4) return bad(e,"MoE upstream guard overlaps a buffer"); }
    return LIE_OK;
}
