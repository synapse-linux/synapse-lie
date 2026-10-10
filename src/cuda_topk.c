/* SPDX-License-Identifier: MIT */
#include "cuda_topk_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
static lie_status clear(lie_cuda_span scratch,uint64_t offset,uint64_t n,void *stream,lie_error *e) {
    cudaError_t status=cudaMemsetAsync((unsigned char *)scratch.data+offset,0,(size_t)n,stream);
    if(status==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,const lie_cuda_topk_step *step,uint32_t integer,lie_error *e) {
    return integer?lie_cuda_topk_i64_launch(a,z,step,e):lie_cuda_topk_launch(a,z,step,e);
}
static lie_status enqueue(const lie_cuda_topk_args *a,uint32_t scalar_bytes,uint32_t sorted,uint32_t integer,lie_error *e) {
    lie_cuda_topk_sizes z;
    TRY(integer?lie_cuda_topk_i64_validate(a,&z,e):scalar_bytes==4?lie_cuda_topk_validate(a,&z,e):lie_cuda_topk_f64_validate(a,&z,e));
    lie_cuda_topk_step step={.scalar_bytes=scalar_bytes};
    if(sorted)TRY(lie_cuda_topk_sort_plan(z.rows,z.k,&step.sort,e));
    if(!z.multiblock) {
        TRY(launch(a,&z,&step,integer,e));
        if(!sorted)return LIE_OK;
        step.op=LIE_TOPK_SORT;return launch(a,&z,&step,integer,e);
    }
    TRY(lie_cuda_topk_scan_check(&a->scan,e));
    step.op=LIE_TOPK_FILL;TRY(launch(a,&z,&step,integer,e));
    TRY(clear(a->scratch,z.cumsum_offset,(uint64_t)z.rows*256*4,a->stream,e));
    TRY(clear(a->scratch,z.within_offset,(uint64_t)z.num_blocks*4,a->stream,e));
    for(int32_t bit=(int32_t)scalar_bytes*8-8;bit>=0;bit-=8) {
        step.current_bit=bit;
        step.op=LIE_TOPK_DIGIT_COUNTS;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_TOPK_CUMSUM;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_TOPK_WITHIN;TRY(launch(a,&z,&step,integer,e));
        step.ping^=1;step.desired_mask|=UINT64_C(255)<<bit;
    }
    step.current_bit=0;
    step.op=LIE_TOPK_KTH_COUNTS;TRY(launch(a,&z,&step,integer,e));
    step.op=LIE_TOPK_SCAN_WITHIN;TRY(launch(a,&z,&step,integer,e));
    step.op=LIE_TOPK_SCAN_KTH;TRY(launch(a,&z,&step,integer,e));
    step.op=LIE_TOPK_GATHER;TRY(launch(a,&z,&step,integer,e));
    if(!sorted)return LIE_OK;
    step.op=LIE_TOPK_SORT;return launch(a,&z,&step,integer,e);
}
lie_status lie_cuda_topk_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    return enqueue(a,4,0,0,e);
}
lie_status lie_cuda_topk_f64_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    return enqueue(a,8,0,0,e);
}
lie_status lie_cuda_topk_i64_enqueue(const lie_cuda_topk_args *a,lie_error *e) {return enqueue(a,8,0,1,e);}
lie_status lie_cuda_topk_sorted_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    return enqueue(a,4,1,0,e);
}
lie_status lie_cuda_topk_f64_sorted_enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    return enqueue(a,8,1,0,e);
}
lie_status lie_cuda_topk_i64_sorted_enqueue(const lie_cuda_topk_args *a,lie_error *e) {return enqueue(a,8,1,1,e);}
