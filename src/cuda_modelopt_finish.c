/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/forward.py::finish at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained. */
#include "lie/cuda_modelopt_finish.h"
#include "lie/cuda_hc.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status cuda_status(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA ModelOpt finish failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
static uint32_t selected(const lie_cuda_modelopt_finish_args *a) {
    return a->prefill?(a->end_count?a->end_count:1):a->rows;
}
static uint32_t last(const lie_cuda_modelopt_finish_args *a) {
    return a->end_count?a->last:a->rows-1;
}
static lie_cuda_row_gather_args gather(const lie_cuda_modelopt_finish_args *a,uint32_t pss) {
    lie_cuda_row_gather_args g={.abi_version=LIE_CUDA_ROW_GATHER_ABI,.struct_bytes=sizeof(g),
        .source_rows=a->rows,.selected_rows=a->end_count,
        .row_elements=pss?(a->mixer.dims/256*a->mixer.streams):
            (a->mixer.dims*a->mixer.streams),
        .element_bytes=pss?4u:2u,.clear_status=!pss,
        .stream=a->mixer.stream,.source=pss?a->pss:a->streams,
        .indices=a->ends,.destination=pss?a->selected_pss:a->selected_streams,
        .status=a->gather_status};
    return g;
}
static lie_cuda_hc_writeback_args writeback(const lie_cuda_modelopt_finish_args *a) {
    const lie_cuda_modelopt_pending *p=a->pending;
    lie_cuda_hc_writeback_args w={.abi_version=LIE_CUDA_HC_ABI,.struct_bytes=sizeof(w),
        .rows=a->rows,.dims=a->mixer.dims,.streams=a->mixer.streams,
        .mode=2,.slots=p->slots,.y_f32=!p->prefill,.stream=a->mixer.stream,
        .h=a->streams,.hout=a->streams,.pss=a->pss,
        .y=p->y,.weights=p->weights,.inject=p->inject};
    return w;
}
lie_status lie_cuda_modelopt_finish_validate(const lie_cuda_modelopt_finish_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_FINISH_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->weights || !a->pending ||
       !a->rows || a->rows>65535 || a->prefill>1 || a->logits>1 ||
       (a->prefill && a->end_count>a->rows) ||
       (!a->prefill && a->end_count) ||
       (a->prefill && a->end_count==1 && a->last>=a->rows) ||
       a->pending->rows!=a->rows || a->pending->prefill!=a->prefill ||
       a->pending->stream!=a->mixer.stream || !a->pending->fault.data ||
       a->pending->fault.bytes<4 || !a->mixer.stream ||
       a->mixer.rows!=selected(a) || !a->mixer.dims ||
       !a->mixer.streams || a->mixer.dims%256 ||
       !same(a->mixer.down_weight,a->weights->mixer.down) ||
       !same(a->mixer.up_weight,a->weights->mixer.up) ||
       !same(a->mixer.scale,a->weights->mixer.scale) ||
       a->mixer.has_inject!=a->weights->mixer.has_inject)
        return bad(e,"Invalid ModelOpt final mixer or pending MoE binding");
    uint64_t row_h=(uint64_t)a->mixer.dims*a->mixer.streams*2;
    uint64_t row_pss=(uint64_t)(a->mixer.dims/256)*a->mixer.streams*4;
    uint64_t h_bytes=(uint64_t)a->rows*row_h;
    uint64_t pss_bytes=(uint64_t)a->rows*row_pss;
    if(!span(a->h,h_bytes,16) || !span(a->streams,h_bytes,16) ||
       !span(a->pss,pss_bytes,4) || overlap(a->h,h_bytes,a->streams,h_bytes) ||
       overlap(a->h,h_bytes,a->pss,pss_bytes) ||
       overlap(a->streams,h_bytes,a->pss,pss_bytes) ||
       overlap(a->pending->fault,4,a->gather_status,4))
        return bad(e,"Invalid ModelOpt finish activation, stream or PSS spans");
    lie_cuda_hc_writeback_args w=writeback(a);
    lie_status s=lie_cuda_hc_writeback_guard_validate(&w,a->pending->fault,e);
    if(s!=LIE_OK)return s;
    lie_cuda_span expected_h=a->streams;
    if(a->prefill && a->end_count>1) {
        lie_cuda_row_gather_args gh=gather(a,0),gp=gather(a,1);
        lie_cuda_row_gather_sizes sizes;
        s=lie_cuda_row_gather_validate(&gh,&sizes,e);if(s!=LIE_OK)return s;
        s=lie_cuda_row_gather_validate(&gp,&sizes,e);if(s!=LIE_OK)return s;
        if(overlap(a->selected_streams,(uint64_t)a->end_count*row_h,a->selected_pss,
                   (uint64_t)a->end_count*row_pss) ||
           overlap(a->selected_streams,(uint64_t)a->end_count*row_h,a->pss,pss_bytes) ||
           overlap(a->selected_pss,(uint64_t)a->end_count*row_pss,a->streams,h_bytes) ||
           overlap(a->selected_streams,(uint64_t)a->end_count*row_h,a->pending->fault,4) ||
           overlap(a->selected_pss,(uint64_t)a->end_count*row_pss,a->pending->fault,4))
            return bad(e,"ModelOpt prompt selections overlap live rows");
        expected_h=a->selected_streams;
    } else if(a->prefill) {
        expected_h=(lie_cuda_span){(char*)a->streams.data+(uint64_t)last(a)*row_h,row_h};
    }
    if(a->mixer.h.data!=expected_h.data ||
       a->mixer.pss.data!=a->pss.data ||
       !span(a->mixer.h,(uint64_t)selected(a)*row_h,16) ||
       !span(a->mixer.pss,(uint64_t)selected(a)*row_pss,4))
        return bad(e,"ModelOpt final mixer rows differ from selected prompt rows");
    lie_cuda_modelopt_hc_sizes hz;
    s=lie_cuda_modelopt_hc_validate(&a->mixer,&hz,e);if(s!=LIE_OK)return s;
    if(a->logits) {
        lie_cuda_modelopt_face_sizes fz;
        s=lie_cuda_modelopt_face_validate(&a->head,&fz,e);if(s!=LIE_OK)return s;
        if(a->head.face!=&a->weights->head || a->head.m!=selected(a) ||
           a->head.prefill!=a->prefill || a->head.stream!=a->mixer.stream ||
           a->head.x.data!=a->mixer.mixed.data)
            return bad(e,"ModelOpt head is not bound to the final mixer output");
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_finish_enqueue(const lie_cuda_modelopt_finish_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_finish_validate(a,e);if(s!=LIE_OK)return s;
    uint64_t row_h=(uint64_t)a->mixer.dims*a->mixer.streams*2;
    uint64_t row_pss=(uint64_t)(a->mixer.dims/256)*a->mixer.streams*4;
    s=cuda_status(cudaMemcpyAsync(a->streams.data,a->h.data,(size_t)((uint64_t)a->rows*row_h),
        cudaMemcpyDeviceToDevice,(cudaStream_t)a->mixer.stream),e);
    if(s!=LIE_OK)return s;
    lie_cuda_hc_writeback_args w=writeback(a);
    s=lie_cuda_hc_writeback_guard_enqueue(&w,a->pending->fault,e);if(s!=LIE_OK)return s;
    if(a->prefill && a->end_count>1) {
        lie_cuda_row_gather_args gh=gather(a,0),gp=gather(a,1);
        s=lie_cuda_row_gather_enqueue(&gh,e);if(s!=LIE_OK)return s;
        s=lie_cuda_row_gather_enqueue(&gp,e);if(s!=LIE_OK)return s;
        s=cuda_status(cudaMemcpyAsync(a->pss.data,a->selected_pss.data,
            (size_t)((uint64_t)a->end_count*row_pss),cudaMemcpyDeviceToDevice,
            (cudaStream_t)a->mixer.stream),e);if(s!=LIE_OK)return s;
    } else if(a->prefill && last(a)) {
        s=cuda_status(cudaMemcpyAsync(a->pss.data,(char*)a->pss.data+(uint64_t)last(a)*row_pss,
            (size_t)row_pss,cudaMemcpyDeviceToDevice,(cudaStream_t)a->mixer.stream),e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_modelopt_hc_enqueue(&a->mixer,e);if(s!=LIE_OK)return s;
    return a->logits?lie_cuda_modelopt_face_enqueue(&a->head,e):LIE_OK;
}
