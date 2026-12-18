/* SPDX-License-Identifier: MIT */
#include "cuda_native_f32_decode.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int overlaps(lie_cuda_span a,lie_cuda_span b) {
    const uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&(x<y?y-x<a.bytes:x-y<b.bytes);
}
lie_status lie_cuda_native_f32_exact_validate(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_cuda_span compact,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    if(!lie_native_f32_decode_shape(a))return LIE_UNSUPPORTED;
    const uint64_t bytes=(uint64_t)a->n*a->k*2u;
    if(!compact.data||(uintptr_t)compact.data%2u||compact.bytes!=bytes||
       bytes>UINTPTR_MAX-(uintptr_t)compact.data||
       overlaps(compact,a->weights)||overlaps(compact,a->x)||
       overlaps(compact,a->output)||overlaps(compact,a->partials))
        return invalid(e,"Native FP32 exact compact loan has invalid extent or aliases operands");
    return LIE_OK;
}
lie_status lie_cuda_native_f32_exact_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_cuda_span compact,lie_error *e) {
    lie_status s=lie_cuda_native_f32_exact_validate(a,compact,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_native_f32_exact_enqueue_validated(a,compact,e);
}
