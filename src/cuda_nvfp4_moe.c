/* SPDX-License-Identifier: MIT */
/* C17 ownership of pinned nvfp4_moe.py::moe operation order. */
#include "lie/cuda_nvfp4_moe.h"
#include "cuda_moe_internal.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data;}
static int same_plan(const lie_cuda_expert_plan *a,const lie_cuda_expert_plan *b) {
    return a->abi_version==b->abi_version && a->struct_bytes==b->struct_bytes &&
        a->rows==b->rows && a->slots==b->slots && a->experts==b->experts &&
        a->prefill==b->prefill && a->route_tile==b->route_tile && a->stream==b->stream &&
        same(a->picks,b->picks) && same(a->members,b->members) &&
        same(a->items,b->items) && same(a->counts,b->counts) &&
        same(a->rank,b->rank) && same(a->hist,b->hist);
}
lie_status lie_cuda_nvfp4_moe_pairs_validate(const lie_cuda_nvfp4_moe_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid NVFP4 MoE ABI");
    const lie_cuda_moe_args *r=&a->route;
    lie_cuda_moe_sizes z;lie_status s=lie_cuda_moe_pairs_layout(r,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_expert_plan_sizes plan;
    s=lie_cuda_expert_plan_validate(&r->plan,&plan,e);if(s!=LIE_OK)return s;
    if(!r->plan.experts || r->plan.experts<2 ||
       (r->plan.prefill && r->plan.route_tile!=16) ||
       r->dims%64 || r->width%64 || r->output.data || r->output.bytes ||
       r->launch.abi_version!=1 || r->launch.struct_bytes!=sizeof(r->launch) ||
       r->launch.device<0 || r->launch.device!=a->routed_gate_up.launch.device ||
       r->launch.device!=a->routed_down.launch.device ||
       !span(r->x,z.x,2) || !span(r->router,z.router,2) ||
       !span(r->logits,z.logits,4) || !span(r->weights,z.weights,4) ||
       !span(r->act,z.act,2) || !span(r->pair_output,z.pair_output,r->plan.prefill?2:4))
        return bad(e,"Invalid NVFP4 MoE route, matrix spans or device");
    const lie_cuda_span route[]={r->x,r->router,r->logits,r->weights,r->act,r->pair_output,
        r->plan.picks,r->plan.members,r->plan.items,r->plan.counts,r->plan.rank,r->plan.hist};
    const uint64_t route_bytes[]={z.x,z.router,z.logits,z.weights,z.act,z.pair_output,
        plan.picks_bytes,plan.members_bytes,plan.items_bytes,plan.counts_bytes,
        plan.rank_bytes,plan.hist_bytes};
    for(unsigned i=0;i<12;++i)for(unsigned j=0;j<i;++j)
        if(overlap(route[i],route_bytes[i],route[j],route_bytes[j]))
            return bad(e,"NVFP4 MoE route buffers overlap");
    const lie_cuda_nvfp4_expert_args *up=&a->routed_gate_up,*down=&a->routed_down;
    lie_cuda_nvfp4_expert_sizes ez;
    s=lie_cuda_nvfp4_expert_validate(up,&ez,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_validate(down,&ez,e);if(s!=LIE_OK)return s;
    if(!same_plan(&r->plan,&up->plan) || !same_plan(&r->plan,&down->plan) ||
       up->epilogue!=2 || up->k!=r->dims || up->n!=r->width ||
       up->input_stride!=r->input_stride || up->skip!=(int32_t)r->plan.experts-1 ||
       !same(up->x,r->x) || !same(up->output,r->act) ||
       down->epilogue!=(r->plan.prefill?3u:0u) ||
       down->k!=r->width || down->n!=r->dims ||
       down->input_stride!=r->width || down->skip!=(int32_t)r->plan.experts-1 ||
       !same(down->x,r->act) || !same(down->output,r->pair_output))
        return bad(e,"NVFP4 routed expert stages differ from the route plan");
    const lie_cuda_nvfp4_shared_args *su=&a->shared_gate_up,*sd=&a->shared_down;
    lie_cuda_nvfp4_shared_sizes gz,dz;
    s=lie_cuda_nvfp4_shared_validate(su,&gz,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_shared_validate(sd,&dz,e);if(s!=LIE_OK)return s;
    const lie_cuda_span temporary[]={su->output,su->partials,sd->output,sd->partials,
        a->shared_activation.activation};
    const uint64_t temporary_bytes[]={gz.output_bytes,gz.partial_bytes,dz.output_bytes,
        dz.partial_bytes,(uint64_t)r->plan.rows*r->width*2};
    for(unsigned i=0;i<5;++i)if(temporary_bytes[i]) {
        for(unsigned j=0;j<12;++j)
            if(overlap(temporary[i],temporary_bytes[i],route[j],route_bytes[j]))
                return bad(e,"NVFP4 shared temporaries overlap route buffers");
        for(unsigned j=0;j<i;++j)
            if(overlap(temporary[i],temporary_bytes[i],temporary[j],temporary_bytes[j]))
                return bad(e,"NVFP4 shared temporaries overlap");
    }
    uintptr_t shared_x=(uintptr_t)r->act.data+(uint64_t)(r->plan.slots-1)*r->width*2;
    uint64_t shared_offset=(uint64_t)(r->plan.slots-1)*r->width*2;
    if(su->m!=r->plan.rows || su->n!=r->width*2 || su->k!=r->dims ||
       su->x_stride!=r->input_stride || su->packed || su->f32 ||
       su->stream!=r->plan.stream || !same(su->x,r->x) ||
       sd->m!=r->plan.rows || sd->n!=r->dims || sd->k!=r->width ||
       sd->x_stride!=r->plan.slots*r->width || sd->packed ||
       sd->f32!=!r->plan.prefill || sd->stream!=r->plan.stream ||
       (uintptr_t)sd->x.data!=shared_x ||
       shared_offset>r->act.bytes || sd->x.bytes>r->act.bytes-shared_offset)
        return bad(e,"NVFP4 shared expert stages differ from the route plan");
    s=lie_cuda_nvfp4_shared_act_validate(&a->shared_activation,e);if(s!=LIE_OK)return s;
    if(a->shared_activation.rows!=r->plan.rows ||
       a->shared_activation.width!=r->width ||
       a->shared_activation.stream!=r->plan.stream ||
       !same(a->shared_activation.gate_up,su->output))
        return bad(e,"NVFP4 shared activation differs from gate/up output");
    const lie_cuda_nvfp4_slot_copy_args *ac=&a->copy_activation,*dc=&a->copy_down;
    s=lie_cuda_nvfp4_slot_copy_validate(ac,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_slot_copy_validate(dc,e);if(s!=LIE_OK)return s;
    if(ac->rows!=r->plan.rows || ac->slots!=r->plan.slots ||
       ac->slot!=r->plan.slots-1 || ac->width!=r->width ||
       ac->scalar_bytes!=2 || ac->stream!=r->plan.stream ||
       !same(ac->source,a->shared_activation.activation) ||
       !same(ac->pairs,r->act) ||
       dc->rows!=r->plan.rows || dc->slots!=r->plan.slots ||
       dc->slot!=r->plan.slots-1 || dc->width!=r->dims ||
       dc->scalar_bytes!=(r->plan.prefill?2u:4u) ||
       dc->stream!=r->plan.stream || !same(dc->source,sd->output) ||
       !same(dc->pairs,r->pair_output))
        return bad(e,"NVFP4 shared slot copies differ from the route plan");
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_moe_pairs_enqueue(const lie_cuda_nvfp4_moe_args *a,lie_error *e) {
    lie_status s=lie_cuda_nvfp4_moe_pairs_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_moe_router(&a->route,e);if(s!=LIE_OK)return s;
    s=lie_cuda_moe_select(&a->route,e);if(s!=LIE_OK)return s;
    s=lie_cuda_experts_route_enqueue(&a->route.plan,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_enqueue(&a->routed_gate_up,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_shared_enqueue(&a->shared_gate_up,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_shared_act_enqueue(&a->shared_activation,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_slot_copy_enqueue(&a->copy_activation,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_enqueue(&a->routed_down,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_shared_enqueue(&a->shared_down,e);if(s!=LIE_OK)return s;
    return lie_cuda_nvfp4_slot_copy_enqueue(&a->copy_down,e);
}
