/* SPDX-License-Identifier: MIT */
#include "cuda_sort_internal.h"
#define TRY(x) do {lie_status s_=(x);if(s_!=LIE_OK)return s_;} while(0)
lie_status lie_cuda_sort_enqueue(const lie_cuda_sort_args *a,lie_error *e) {
    lie_cuda_sort_sizes z;TRY(lie_cuda_sort_validate(a,&z,e));
    if(z.kind==LIE_CUDA_SORT_IDENTITY)return LIE_OK;
    TRY(lie_cuda_sort_sdk_check(&a->sdk,e));
    lie_cuda_sort_step step={0};
    if(!a->mode)return lie_cuda_sort_launch(a,&z,&step,e);
    if(z.kind==LIE_CUDA_SORT_LARGE_SEGMENTS) {
        step.op=LIE_SORT_FILL_REVERSE;TRY(lie_cuda_sort_launch(a,&z,&step,e));
        step.op=LIE_SORT_PAIRS;
        for(uint32_t row=0;row<z.rows;++row) {step.row=row;TRY(lie_cuda_sort_launch(a,&z,&step,e));}
    } else if(z.kind==LIE_CUDA_SORT_FULL_SEGMENTS) {
        step.op=LIE_SORT_FILL_PAIRS;TRY(lie_cuda_sort_launch(a,&z,&step,e));
        step.op=LIE_SORT_PAIRS;TRY(lie_cuda_sort_launch(a,&z,&step,e));
        step.op=LIE_SORT_SEGMENT_KEYS;TRY(lie_cuda_sort_launch(a,&z,&step,e));
        step.op=LIE_SORT_POSTPROCESS;TRY(lie_cuda_sort_launch(a,&z,&step,e));
    } else {
        step.op=LIE_SORT_FILL_REVERSE;TRY(lie_cuda_sort_launch(a,&z,&step,e));
        step.op=LIE_SORT_SEGMENTED_PAIRS;TRY(lie_cuda_sort_launch(a,&z,&step,e));
    }
    return LIE_OK;
}
