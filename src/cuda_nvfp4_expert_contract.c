/* SPDX-License-Identifier: MIT */
/* Shape/loan contract for pinned TensorFold cuda/nvfp4/experts.cu. */
#include "lie/cuda_nvfp4_experts.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<an:x-y<bn;
}
lie_status lie_cuda_nvfp4_expert_plan(const lie_cuda_nvfp4_expert_args *a,
                                      lie_cuda_nvfp4_expert_sizes *out,lie_error *e) {
    if(!a || !out)return fail(e,"Missing NVFP4 expert arguments");
    lie_cuda_expert_plan_sizes p;
    lie_status s=lie_cuda_expert_plan_layout(&a->plan,&p,e);if(s!=LIE_OK)return s;
    if(a->plan.experts<2 || (a->plan.prefill && a->plan.route_tile!=16) ||
       !a->n || a->n%32 || !a->k || a->k%32 ||
       a->n>1048576 || a->k>1048576 || a->input_stride<a->k ||
       a->input_stride>INT_MAX || a->input_stride%8 ||
       (a->epilogue!=0 && a->epilogue!=2 && a->epilogue!=3) ||
       (a->epilogue==3 && !a->plan.prefill) ||
       !isfinite(a->limit) || a->limit<0 || (a->epilogue!=2 && a->limit!=0) ||
       a->skip< -1 || a->skip>=(int32_t)a->plan.experts ||
       (uint64_t)p.max_items*(a->n/32)>INT_MAX ||
       a->launch.abi_version!=1 || a->launch.struct_bytes!=sizeof(a->launch) ||
       a->launch.device<0 || !a->launch.blocks_gate ||
       !a->launch.blocks_down_f32 || !a->launch.blocks_down_bf16)
        return fail(e,"Invalid NVFP4 expert shape, route tile or launch preparation");
    uint32_t rows=a->epilogue==2?a->plan.rows:p.pairs;
    uint32_t matrices=a->epilogue==2?2:1;
    /* The last plan entry is the shared expert, skipped before W/scale reads.
     * The original Experts4 arrays contain only the routed entries. */
    uint32_t resident_experts=a->skip==(int32_t)a->plan.experts-1?
        a->plan.experts-1:a->plan.experts;
    uint64_t x=((uint64_t)(rows-1)*a->input_stride+a->k)*2;
    uint64_t weights=(uint64_t)resident_experts*(a->n/32)*(a->k/32)*matrices*144*4;
    uint64_t scale=(uint64_t)resident_experts*matrices*4;
    uint64_t output=(uint64_t)p.pairs*a->n*(a->epilogue?2:4);
    if(x>SIZE_MAX || weights>SIZE_MAX || scale>SIZE_MAX || output>SIZE_MAX)
        return fail(e,"NVFP4 expert span exceeds address space");
    *out=(lie_cuda_nvfp4_expert_sizes){x,weights,scale,output,(uint64_t)p.max_items*(a->n/32)};
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_expert_validate(const lie_cuda_nvfp4_expert_args *a,
                                          lie_cuda_nvfp4_expert_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_expert_sizes z;
    lie_status s=lie_cuda_nvfp4_expert_plan(a,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_expert_plan_sizes p;
    s=lie_cuda_expert_plan_validate(&a->plan,&p,e);if(s!=LIE_OK)return s;
    if(!out || !span(a->x,z.input_bytes,16) || !span(a->weights,z.weight_bytes,16) ||
       !span(a->scale,z.scale_bytes,4) || !span(a->output,z.output_bytes,a->epilogue?2:4))
        return fail(e,"Invalid NVFP4 expert GPU spans");
    const lie_cuda_span input[]={a->x,a->weights,a->scale};
    const uint64_t input_bytes[]={z.input_bytes,z.weight_bytes,z.scale_bytes};
    const lie_cuda_span scratch[]={a->plan.picks,a->plan.members,a->plan.items,
        a->plan.counts,a->plan.rank,a->plan.hist};
    const uint64_t scratch_bytes[]={p.picks_bytes,p.members_bytes,p.items_bytes,
        p.counts_bytes,p.rank_bytes,p.hist_bytes};
    for(unsigned i=0;i<3;++i) {
        if(overlap(input[i],input_bytes[i],a->output,z.output_bytes))
            return fail(e,"NVFP4 expert output overlaps input or route storage");
        for(unsigned j=0;j<6;++j)
            if(scratch_bytes[j] && overlap(input[i],input_bytes[i],scratch[j],scratch_bytes[j]))
                return fail(e,"NVFP4 expert input overlaps route storage");
    }
    for(unsigned j=0;j<6;++j)
        if(scratch_bytes[j] && overlap(scratch[j],scratch_bytes[j],a->output,z.output_bytes))
            return fail(e,"NVFP4 expert output overlaps route storage");
    *out=z;return LIE_OK;
}
