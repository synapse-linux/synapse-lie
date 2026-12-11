/* SPDX-License-Identifier: MIT */
#include "lie/cuda_experts.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t size,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && size<=s.bytes && size<=SIZE_MAX && size<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && x<y+m && y<x+n;
}
lie_status lie_cuda_expert_plan_layout(const lie_cuda_expert_plan *p,lie_cuda_expert_plan_sizes *s,lie_error *e) {
    if (!p || !s || p->abi_version!=LIE_CUDA_EXPERT_ABI || p->struct_bytes!=sizeof(*p) ||
        !p->rows || !p->slots || !p->experts || p->experts>1024 || p->slots>p->experts || p->prefill>1 ||
        (p->route_tile && (!p->prefill || (p->route_tile != 16u &&
         p->route_tile != LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE))) ||
        (uint64_t)p->rows*p->slots>INT_MAX-1024u)
        return invalid(e,"Invalid grouped-expert plan ABI, dimensions or mode");
    uint32_t pairs=p->rows*p->slots,tile=p->route_tile?p->route_tile:(p->prefill?64:16);
    uint32_t items=(pairs<p->experts?pairs:p->experts)+pairs/tile;
    *s=(lie_cuda_expert_plan_sizes){pairs,items,tile,(uint64_t)pairs*4,(uint64_t)pairs*4,
        (uint64_t)items*12,12,pairs>1024?(uint64_t)pairs*4:0,
        pairs>1024?(uint64_t)((pairs+1023)/1024)*p->experts*4:0};
    return LIE_OK;
}
lie_status lie_cuda_expert_plan_validate(const lie_cuda_expert_plan *p,lie_cuda_expert_plan_sizes *s,lie_error *e) {
    lie_status result=lie_cuda_expert_plan_layout(p,s,e);if (result!=LIE_OK) return result;
    lie_cuda_span buffers[]={p->picks,p->members,p->items,p->counts,p->rank,p->hist};
    uint64_t lengths[]={s->picks_bytes,s->members_bytes,s->items_bytes,s->counts_bytes,s->rank_bytes,s->hist_bytes};
    if (!p->stream) return invalid(e,"Grouped experts require an owned non-default stream");
    for (unsigned i=0;i<6;++i) {
        if (lengths[i] && !span(buffers[i],lengths[i],4)) return invalid(e,"Invalid grouped-expert plan capacity or alignment");
        for (unsigned j=0;j<i;++j)
            if (overlap(buffers[i],lengths[i],buffers[j],lengths[j])) return invalid(e,"Grouped-expert plan buffers overlap");
    }
    return LIE_OK;
}
lie_status lie_cuda_expert_validate(const lie_cuda_expert_args *a,lie_cuda_expert_sizes *s,lie_error *e) {
    if (!a || !s) return invalid(e,"Missing grouped-expert arguments");
    lie_cuda_expert_plan_sizes plan;lie_status result=lie_cuda_expert_plan_validate(&a->plan,&plan,e);
    if (result!=LIE_OK) return result;
    if (plan.tile == LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE ||
        !a->n || !a->k || a->n%32 || a->k%32 || a->n>1048576 || a->k>1048576 ||
        a->input_stride<a->k || a->input_stride>INT_MAX || a->input_stride%8 ||
        (a->epilogue!=0 && a->epilogue!=2 && !(a->plan.prefill && a->epilogue==3)) ||
        !isfinite(a->limit) || a->limit<0 || (a->epilogue!=2 && a->limit!=0) ||
        a->launch.abi_version!=LIE_CUDA_EXPERT_ABI || a->launch.struct_bytes!=sizeof(a->launch) || a->launch.device<0 ||
        !a->launch.decode_blocks_f32 || !a->launch.decode_blocks_gate ||
        a->launch.decode_blocks_f32>INT_MAX/4u || a->launch.decode_blocks_gate>INT_MAX/4u ||
        (uint64_t)plan.max_items*(a->n/32)>INT_MAX-1024u ||
        (uint64_t)plan.max_items*(a->n/32)+4ull*(a->epilogue==2?a->launch.decode_blocks_gate:a->launch.decode_blocks_f32)>INT_MAX)
        return invalid(e,"Invalid grouped-expert matrix geometry, launch preparation or epilogue");
    uint32_t rows=a->epilogue==2?a->plan.rows:plan.pairs,matrices=a->epilogue==2?2:1;
    *s=(lie_cuda_expert_sizes){((uint64_t)(rows-1)*a->input_stride+a->k)*2,
        (uint64_t)a->plan.experts*(a->n/32)*(a->k/32)*matrices*640,
        (uint64_t)plan.pairs*a->n*(a->epilogue?2:4)};
    if (!span(a->x,s->input_bytes,16) || !span(a->weights,s->weight_bytes,16) ||
        !span(a->output,s->output_bytes,a->epilogue?4:8) ||
        overlap(a->output,s->output_bytes,a->x,s->input_bytes) || overlap(a->output,s->output_bytes,a->weights,s->weight_bytes))
        return invalid(e,"Invalid grouped-expert matrix spans or output overlap");
    lie_cuda_span scratch[]={a->plan.picks,a->plan.members,a->plan.items,a->plan.counts,a->plan.rank,a->plan.hist};
    uint64_t lengths[]={plan.picks_bytes,plan.members_bytes,plan.items_bytes,plan.counts_bytes,plan.rank_bytes,plan.hist_bytes};
    for (unsigned i=0;i<6;++i)
        if (overlap(a->x,s->input_bytes,scratch[i],lengths[i]) ||
            overlap(a->weights,s->weight_bytes,scratch[i],lengths[i]) ||
            overlap(a->output,s->output_bytes,scratch[i],lengths[i]))
            return invalid(e,"Grouped-expert matrix spans overlap plan storage");
    return LIE_OK;
}
