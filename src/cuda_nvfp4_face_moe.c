/* SPDX-License-Identifier: MIT */
/* ModelOpt mixed shared-face branch of pinned nvfp4_moe.py::moe. */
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
static int same_plan(const lie_cuda_expert_plan *a,const lie_cuda_expert_plan *b) {
    return a->abi_version==b->abi_version && a->struct_bytes==b->struct_bytes &&
        a->rows==b->rows && a->slots==b->slots && a->experts==b->experts &&
        a->prefill==b->prefill && a->route_tile==b->route_tile && a->stream==b->stream &&
        a->picks.data==b->picks.data && a->members.data==b->members.data &&
        a->items.data==b->items.data && a->counts.data==b->counts.data &&
        a->rank.data==b->rank.data && a->hist.data==b->hist.data;
}

lie_status lie_cuda_nvfp4_face_moe_pairs_validate(const lie_cuda_nvfp4_face_moe_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid ModelOpt face MoE ABI");
    const lie_cuda_moe_args *r=&a->route;
    lie_cuda_moe_sizes z;
    lie_status s=lie_cuda_moe_pairs_layout(r,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_expert_plan_sizes plan;
    s=lie_cuda_expert_plan_validate(&r->plan,&plan,e);if(s!=LIE_OK)return s;
    if(r->plan.experts<2 || (r->plan.prefill && r->plan.route_tile!=16) ||
       r->dims%64 || r->width%64 || r->output.data || r->output.bytes ||
       r->launch.abi_version!=1 || r->launch.struct_bytes!=sizeof(r->launch) ||
       r->launch.device<0 || r->launch.device!=a->routed_gate_up.launch.device ||
       r->launch.device!=a->routed_down.launch.device ||
       !span(r->x,z.x,2) || !span(r->router,z.router,2) ||
       !span(r->logits,z.logits,4) || !span(r->weights,z.weights,4) ||
       !span(r->act,z.act,2) || !span(r->pair_output,z.pair_output,r->plan.prefill?2:4))
        return bad(e,"Invalid ModelOpt face MoE route spans or device");
    const lie_cuda_span route[]={r->x,r->router,r->logits,r->weights,r->act,r->pair_output,
        r->plan.picks,r->plan.members,r->plan.items,r->plan.counts,r->plan.rank,r->plan.hist};
    const uint64_t route_bytes[]={z.x,z.router,z.logits,z.weights,z.act,z.pair_output,
        plan.picks_bytes,plan.members_bytes,plan.items_bytes,plan.counts_bytes,
        plan.rank_bytes,plan.hist_bytes};
    for(unsigned i=0;i<12;++i)for(unsigned j=0;j<i;++j)
        if(overlap(route[i],route_bytes[i],route[j],route_bytes[j]))
            return bad(e,"ModelOpt face MoE route buffers overlap");

    const lie_cuda_nvfp4_expert_args *up=&a->routed_gate_up,*down=&a->routed_down;
    lie_cuda_nvfp4_expert_sizes ez;
    s=lie_cuda_nvfp4_expert_validate(up,&ez,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_validate(down,&ez,e);if(s!=LIE_OK)return s;
    if(!same_plan(&r->plan,&up->plan) || !same_plan(&r->plan,&down->plan) ||
       up->epilogue!=2 || up->k!=r->dims || up->n!=r->width ||
       up->input_stride!=r->input_stride || up->skip!=(int32_t)r->plan.experts-1 ||
       up->x.data!=r->x.data || up->output.data!=r->act.data ||
       down->epilogue!=(r->plan.prefill?3u:0u) ||
       down->k!=r->width || down->n!=r->dims ||
       down->input_stride!=r->width || down->skip!=(int32_t)r->plan.experts-1 ||
       down->x.data!=r->act.data || down->output.data!=r->pair_output.data)
        return bad(e,"ModelOpt routed expert stages differ from route plan");

    const lie_cuda_modelopt_face_args *gu=&a->shared_gate_up,*dn=&a->shared_down;
    lie_cuda_modelopt_face_sizes gz,dz;
    s=lie_cuda_modelopt_face_validate(gu,&gz,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_validate(dn,&dz,e);if(s!=LIE_OK)return s;
    uint64_t shared_offset=(uint64_t)(r->plan.slots-1)*r->width*2;
    if(gu->m!=r->plan.rows || gu->face->rows!=r->width*2 ||
       gu->face->columns!=r->dims || gu->x_stride!=r->input_stride ||
       gu->stream!=r->plan.stream || gu->prefill!=r->plan.prefill ||
       gu->x.data!=r->x.data ||
       dn->m!=r->plan.rows || dn->face->rows!=r->dims ||
       dn->face->columns!=r->width || dn->x_stride!=r->plan.slots*r->width ||
       dn->stream!=r->plan.stream || dn->prefill!=r->plan.prefill ||
       shared_offset>r->act.bytes ||
       (uintptr_t)dn->x.data!=(uintptr_t)r->act.data+shared_offset ||
       dn->x.bytes>r->act.bytes-shared_offset)
        return bad(e,"ModelOpt shared face stages differ from route plan");
    s=lie_cuda_nvfp4_shared_act_validate(&a->shared_activation,e);if(s!=LIE_OK)return s;
    if(a->shared_activation.rows!=r->plan.rows ||
       a->shared_activation.width!=r->width ||
       a->shared_activation.stream!=r->plan.stream ||
       a->shared_activation.gate_up.data!=gu->output.data)
        return bad(e,"ModelOpt shared activation differs from gate/up face");
    const lie_cuda_span temporary[]={gu->output,gu->temporary,gu->partials,
        dn->output,dn->temporary,dn->partials,a->shared_activation.activation};
    const uint64_t temporary_bytes[]={gz.output_bytes,gz.temporary_bytes,gz.partial_bytes,
        dz.output_bytes,dz.temporary_bytes,dz.partial_bytes,
        (uint64_t)r->plan.rows*r->width*2};
    for(unsigned i=0;i<7;++i)if(temporary_bytes[i]) {
        for(unsigned j=0;j<12;++j)
            if(overlap(temporary[i],temporary_bytes[i],route[j],route_bytes[j]))
                return bad(e,"ModelOpt shared face temporary overlaps route buffer");
        for(unsigned j=0;j<i;++j)
            if(overlap(temporary[i],temporary_bytes[i],temporary[j],temporary_bytes[j]))
                return bad(e,"ModelOpt shared face temporaries overlap");
    }

    const lie_cuda_nvfp4_slot_copy_args *ac=&a->copy_activation;
    s=lie_cuda_nvfp4_slot_copy_validate(ac,e);if(s!=LIE_OK)return s;
    if(ac->rows!=r->plan.rows || ac->slots!=r->plan.slots ||
       ac->slot!=r->plan.slots-1 || ac->width!=r->width ||
       ac->scalar_bytes!=2 || ac->stream!=r->plan.stream ||
       ac->source.data!=a->shared_activation.activation.data ||
       ac->pairs.data!=r->act.data)
        return bad(e,"ModelOpt shared activation slot differs from route plan");
    if(r->plan.prefill) {
        const lie_cuda_nvfp4_slot_copy_args *dc=&a->copy_down_prompt;
        s=lie_cuda_nvfp4_slot_copy_validate(dc,e);if(s!=LIE_OK)return s;
        if(dc->rows!=r->plan.rows || dc->slots!=r->plan.slots ||
           dc->slot!=r->plan.slots-1 || dc->width!=r->dims ||
           dc->scalar_bytes!=2 || dc->stream!=r->plan.stream ||
           dc->source.data!=dn->output.data || dc->pairs.data!=r->pair_output.data)
            return bad(e,"ModelOpt prompt down slot differs from route plan");
    } else {
        const lie_cuda_nvfp4_slot_bf16_f32_args *dc=&a->copy_down_decode;
        s=lie_cuda_nvfp4_slot_bf16_f32_validate(dc,e);if(s!=LIE_OK)return s;
        if(dc->rows!=r->plan.rows || dc->slots!=r->plan.slots ||
           dc->slot!=r->plan.slots-1 || dc->width!=r->dims ||
           dc->stream!=r->plan.stream || dc->source.data!=dn->output.data ||
           dc->pairs.data!=r->pair_output.data)
            return bad(e,"ModelOpt decode down cast differs from route plan");
    }
    return LIE_OK;
}

lie_status lie_cuda_nvfp4_face_moe_pairs_enqueue(const lie_cuda_nvfp4_face_moe_args *a,lie_error *e) {
    lie_status s=lie_cuda_nvfp4_face_moe_pairs_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_moe_router(&a->route,e);if(s!=LIE_OK)return s;
    s=lie_cuda_moe_select(&a->route,e);if(s!=LIE_OK)return s;
    s=lie_cuda_experts_route_enqueue(&a->route.plan,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_enqueue(&a->routed_gate_up,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_enqueue(&a->shared_gate_up,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_shared_act_enqueue(&a->shared_activation,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_slot_copy_enqueue(&a->copy_activation,e);if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_enqueue(&a->routed_down,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_enqueue(&a->shared_down,e);if(s!=LIE_OK)return s;
    return a->route.plan.prefill?
        lie_cuda_nvfp4_slot_copy_enqueue(&a->copy_down_prompt,e):
        lie_cuda_nvfp4_slot_bf16_f32_enqueue(&a->copy_down_decode,e);
}
