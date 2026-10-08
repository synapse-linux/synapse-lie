/* SPDX-License-Identifier: MIT */
/* Shared C17 grouped-expert control. Selected numerical bodies stay isolated. */
#include "cuda_experts_internal.h"
#include <stdio.h>

static lie_status result(cudaError_t r,lie_error *e) {
    if(r==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA grouped experts failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_experts_prepare_shared(lie_kernel_setup *setup,lie_cuda_expert_launch *out,lie_error *e) {
    if(!out)return LIE_INVALID;
    lie_cuda_expert_launch p={LIE_CUDA_EXPERT_ABI,sizeof(p),0,0,0};int device=0,sms=0;
    cudaError_t r=cudaGetDevice(&device);if(r!=cudaSuccess)return result(r,e);
    p.device=device;r=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(r==cudaSuccess)r=lie_expert_decode_prepare(sms,&p);
    if(r!=cudaSuccess)return result(r,e);
    lie_status st=lie_expert_prefill_prepare(setup,e);if(st!=LIE_OK)return st;
    *out=p;return LIE_OK;
}
lie_status lie_cuda_experts_prepare(lie_cuda_expert_launch *out,lie_error *e) {
    return lie_cuda_experts_prepare_shared(NULL,out,e);
}
lie_status lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *a,lie_error *e) {
    lie_cuda_expert_plan_sizes sizes;lie_status s=lie_cuda_expert_plan_validate(a,&sizes,e);
    return s==LIE_OK?result(lie_expert_route(a,&sizes),e):s;
}
lie_status lie_cuda_experts_enqueue(const lie_cuda_expert_args *a,lie_error *e) {
    lie_cuda_expert_sizes sizes;lie_status s=lie_cuda_expert_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    int current=0;cudaError_t r=cudaGetDevice(&current);if(r!=cudaSuccess)return result(r,e);
    if(current!=a->launch.device) {
        if(e)snprintf(e->message,sizeof(e->message),"Grouped-expert launch belongs to another CUDA device");
        return LIE_WRONG_OWNER;
    }
    lie_cuda_expert_plan_sizes plan;lie_cuda_expert_plan_layout(&a->plan,&plan,NULL);
    return result(a->plan.prefill?lie_expert_prefill(a,&plan):lie_expert_decode(a,&plan),e);
}
