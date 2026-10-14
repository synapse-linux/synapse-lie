/* SPDX-License-Identifier: MIT */
/* Borrowed TensorFold ModelOpt routed/shared MoE geometry on one CUDA queue. */
#include "lie/cuda_modelopt_bind.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int views(const lie_cuda_qwen_buffers_view *b,
                 const lie_cuda_modelopt_scratch_view *s,uint32_t rows) {
    return b && b->layout && b->stream && s && s->layout &&
        s->stream==b->stream && rows && rows<=b->layout->options.rows &&
        rows<=s->layout->options.rows &&
        b->layout->options.world==1 &&
        b->layout->options.prefill==s->layout->options.prefill &&
        b->layout->options.moe_prefill==s->layout->options.moe_prefill &&
        b->layout->options.abi_version==LIE_CUDA_QWEN_BUFFERS_ABI &&
        s->layout->options.abi_version==LIE_CUDA_MODELOPT_SCRATCH_ABI;
}
static lie_cuda_moe_args route(const lie_cuda_qwen_buffers_view *b,
    lie_cuda_span router,uint32_t rows,float limit,lie_cuda_span counts,
    const lie_cuda_modelopt_moe_launches *launches) {
    const lie_cuda_span *p=b->tensors;
    lie_cuda_moe_args r={.abi_version=LIE_CUDA_MOE_ABI,.struct_bytes=sizeof(r),
        .dims=b->layout->hidden,.width=b->layout->width,
        .input_stride=b->layout->hidden,.limit=limit,
        .launch=launches->route,.x=p[LIE_QWB_MIXED],.router=router,
        .logits=p[LIE_QWB_MOE_LOGITS],.weights=p[LIE_QWB_MOE_WTS],
        .act=p[LIE_QWB_MOE_ACT],.pair_output=p[LIE_QWB_MOE_Y]};
    r.plan=(lie_cuda_expert_plan){.abi_version=LIE_CUDA_EXPERT_ABI,
        .struct_bytes=sizeof(r.plan),.rows=rows,.slots=b->layout->slots,
        .experts=b->layout->experts,.prefill=b->layout->options.moe_prefill,
        .route_tile=16,.stream=b->stream,.picks=p[LIE_QWB_MOE_PICK],
        .members=p[LIE_QWB_MOE_MEMBERS],.items=p[LIE_QWB_MOE_ITEMS],
        .counts=counts,.rank=p[LIE_QWB_MOE_RANK],
        .hist=p[LIE_QWB_MOE_HIST]};
    return r;
}
static void routed(const lie_cuda_moe_args *r,
    const lie_cuda_qwen_modelopt_routed_weights *w,
    lie_cuda_nvfp4_expert_launch launch,
    lie_cuda_nvfp4_expert_args *up,lie_cuda_nvfp4_expert_args *down) {
    *up=(lie_cuda_nvfp4_expert_args){.plan=r->plan,.launch=launch,
        .k=r->dims,.n=r->width,.input_stride=r->input_stride,
        .epilogue=2,.limit=r->limit,.skip=(int32_t)r->plan.experts-1,
        .x=r->x,.weights=w->gate_up,.scale=w->up_scale,.output=r->act};
    *down=(lie_cuda_nvfp4_expert_args){.plan=r->plan,.launch=launch,
        .k=r->width,.n=r->dims,.input_stride=r->width,
        .epilogue=r->plan.prefill?3u:0u,
        .skip=(int32_t)r->plan.experts-1,.x=r->act,
        .weights=w->down,.scale=w->down_scale,.output=r->pair_output};
}
static lie_cuda_span shared_slot(lie_cuda_moe_args route) {
    uint64_t offset=(uint64_t)(route.plan.slots-1)*route.width*2;
    lie_cuda_span act=route.act;
    if(!act.data || offset>act.bytes)return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)act.data+offset,act.bytes-offset};
}
static lie_cuda_nvfp4_shared_act_args activation(const lie_cuda_moe_args *r,
    const lie_cuda_modelopt_scratch_view *s) {
    return (lie_cuda_nvfp4_shared_act_args){.abi_version=1,
        .struct_bytes=sizeof(lie_cuda_nvfp4_shared_act_args),
        .rows=r->plan.rows,.width=r->width,.stream=r->plan.stream,
        .gate_up=s->span[LIE_MODELOPT_SCRATCH_SHARED_GATE_UP],
        .activation=s->span[LIE_MODELOPT_SCRATCH_SHARED_ACTIVATION]};
}
static lie_cuda_nvfp4_slot_copy_args copy(const lie_cuda_moe_args *r,
    lie_cuda_span source,lie_cuda_span pairs,uint32_t width,uint32_t bytes) {
    return (lie_cuda_nvfp4_slot_copy_args){.abi_version=1,
        .struct_bytes=sizeof(lie_cuda_nvfp4_slot_copy_args),
        .rows=r->plan.rows,.slots=r->plan.slots,
        .slot=r->plan.slots-1,.width=width,.scalar_bytes=bytes,
        .stream=r->plan.stream,.source=source,.pairs=pairs};
}
lie_status lie_cuda_modelopt_bind_plain_moe(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_plain_moe_weights *w,uint32_t rows,float limit,
    lie_cuda_span counts,
    const lie_cuda_modelopt_moe_launches *launches,
    lie_cuda_nvfp4_moe_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !launches || !out)
        return bad(e,"ModelOpt plain MoE resources differ from the buffer window");
    lie_cuda_nvfp4_moe_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.route=route(b,w->plain.router,rows,limit,counts,launches);
    routed(&a.route,&w->routed,launches->numerical,
        &a.routed_gate_up,&a.routed_down);
    const lie_cuda_moe_args *r=&a.route;
    a.shared_gate_up=(lie_cuda_nvfp4_shared_args){.abi_version=1,
        .struct_bytes=sizeof(a.shared_gate_up),.m=rows,
        .n=2*r->width,.k=r->dims,.x_stride=r->input_stride,
        .stream=b->stream,.x=r->x,.weight=w->plain.gate_up_bits,
        .scale=w->plain.gate_up_scale,.scale2=w->plain.gate_up_scale2,
        .output=s->span[LIE_MODELOPT_SCRATCH_SHARED_GATE_UP],
        .partials=s->span[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A]};
    a.shared_activation=activation(r,s);
    a.copy_activation=copy(r,a.shared_activation.activation,r->act,r->width,2);
    a.shared_down=(lie_cuda_nvfp4_shared_args){.abi_version=1,
        .struct_bytes=sizeof(a.shared_down),.m=rows,
        .n=r->dims,.k=r->width,.x_stride=r->plan.slots*r->width,
        .f32=!r->plan.prefill,.stream=b->stream,
        .x=shared_slot(*r),.weight=w->plain.down_bits,
        .scale=w->plain.down_scale,.scale2=w->plain.down_scale2,
        .output=s->span[LIE_MODELOPT_SCRATCH_SHARED_DOWN],
        .partials=s->span[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B]};
    a.copy_down=copy(r,a.shared_down.output,r->pair_output,r->dims,
        r->plan.prefill?2:4);
    lie_status status=lie_cuda_nvfp4_moe_pairs_validate(&a,e);
    if(status==LIE_OK)*out=a;
    return status;
}
lie_status lie_cuda_modelopt_bind_face_moe(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_face_moe_weights *w,uint32_t rows,float limit,
    lie_cuda_span counts,
    const lie_cuda_modelopt_moe_launches *launches,
    lie_cuda_nvfp4_face_moe_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !launches || !out)
        return bad(e,"ModelOpt face MoE resources differ from the buffer window");
    lie_cuda_nvfp4_face_moe_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.route=route(b,w->shared.router,rows,limit,counts,launches);
    routed(&a.route,&w->routed,launches->numerical,
        &a.routed_gate_up,&a.routed_down);
    const lie_cuda_moe_args *r=&a.route;
    lie_status status=lie_cuda_modelopt_bind_face(b,s,&w->shared.gate_up,
        rows,r->input_stride,r->x,
        s->span[LIE_MODELOPT_SCRATCH_SHARED_GATE_UP],r->plan.prefill,0,&a.shared_gate_up,e);
    if(status!=LIE_OK)return status;
    a.shared_activation=activation(r,s);
    a.copy_activation=copy(r,a.shared_activation.activation,r->act,r->width,2);
    status=lie_cuda_modelopt_bind_face(b,s,&w->shared.down,rows,
        r->plan.slots*r->width,shared_slot(*r),
        s->span[LIE_MODELOPT_SCRATCH_SHARED_DOWN],r->plan.prefill,1,&a.shared_down,e);
    if(status!=LIE_OK)return status;
    if(r->plan.prefill)
        a.copy_down_prompt=copy(r,a.shared_down.output,r->pair_output,r->dims,2);
    else a.copy_down_decode=(lie_cuda_nvfp4_slot_bf16_f32_args){
        .abi_version=1,.struct_bytes=sizeof(a.copy_down_decode),
        .rows=rows,.slots=r->plan.slots,.slot=r->plan.slots-1,
        .width=r->dims,.stream=b->stream,
        .source=a.shared_down.output,.pairs=r->pair_output};
    status=lie_cuda_nvfp4_face_moe_pairs_validate(&a,e);
    if(status==LIE_OK)*out=a;
    return status;
}
