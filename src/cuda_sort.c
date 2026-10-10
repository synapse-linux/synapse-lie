/* SPDX-License-Identifier: MIT */
#include "cuda_sort_internal.h"
#define TRY(x) do {lie_status s_=(x);if(s_!=LIE_OK)return s_;} while(0)
static lie_status launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,const lie_cuda_sort_step *step,uint32_t integer,lie_error *e) {
    return integer?lie_cuda_sort_i64_launch(a,z,step,e):lie_cuda_sort_launch(a,z,step,e);
}
static lie_status enqueue(const lie_cuda_sort_args *a,uint32_t integer,lie_error *e) {
    lie_cuda_sort_sizes z;TRY(integer?lie_cuda_sort_i64_validate(a,&z,e):lie_cuda_sort_validate(a,&z,e));
    if(z.kind==LIE_CUDA_SORT_IDENTITY)return LIE_OK;
    TRY(lie_cuda_sort_sdk_check(&a->sdk,e));
    lie_cuda_sort_step step={0};
    if(!a->mode)return launch(a,&z,&step,integer,e);
    if(z.kind==LIE_CUDA_SORT_LARGE_SEGMENTS) {
        step.op=LIE_SORT_FILL_REVERSE;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_SORT_PAIRS;
        for(uint32_t row=0;row<z.rows;++row) {step.row=row;TRY(launch(a,&z,&step,integer,e));}
    } else if(z.kind==LIE_CUDA_SORT_FULL_SEGMENTS) {
        step.op=LIE_SORT_FILL_PAIRS;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_SORT_PAIRS;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_SORT_SEGMENT_KEYS;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_SORT_POSTPROCESS;TRY(launch(a,&z,&step,integer,e));
    } else {
        step.op=LIE_SORT_FILL_REVERSE;TRY(launch(a,&z,&step,integer,e));
        step.op=LIE_SORT_SEGMENTED_PAIRS;TRY(launch(a,&z,&step,integer,e));
    }
    return LIE_OK;
}
lie_status lie_cuda_sort_enqueue(const lie_cuda_sort_args *a,lie_error *e) {return enqueue(a,0,e);}
lie_status lie_cuda_sort_i64_enqueue(const lie_cuda_sort_args *a,lie_error *e) {return enqueue(a,1,e);}
