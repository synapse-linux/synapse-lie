/* SPDX-License-Identifier: MIT */
/* Host bridge regression: no device arithmetic or allocation. */
#define main retained_native_fixture_main
#include "test_qwen4exp_native_dense_contract.c"
#undef main
#include "lie/cuda_ds4_dense_prefill.h"
static unsigned handles,blas_calls;
lie_status lie_cuda_qwen4exp_weights_dense_prefill_handle(
    lie_cuda_qwen4exp_weights *w,void **out,lie_error *e) {
    (void)e;assert(w);++handles;*out=(void *)(uintptr_t)1;return LIE_OK;
}
lie_status lie_cuda_ds4_dense_enqueue(const lie_cuda_ds4_dense_args *a,lie_error *e) {
    lie_cuda_ds4_dense_sizes z;lie_status s=lie_cuda_ds4_dense_validate(a,&z,e);
    if(s==LIE_OK)++blas_calls;
    return s;
}
int main(void) {
    const uint32_t m=2048,n=10240,k=2560;
    lie_cuda_qwen4exp_tensor_view w={.rank=2,.type=LIE_GGUF_Q8_0,
        .dimensions={k,n},.owner=(void *)(uintptr_t)1,
        .encoded={(void *)(uintptr_t)0x100000000ull,(uint64_t)n*(k/32u)*34u}};
    lie_cuda_span x={(void *)(uintptr_t)0x200000000ull,(uint64_t)m*k*2u};
    lie_cuda_span y={(void *)(uintptr_t)0x300000000ull,(uint64_t)m*n*2u};
    lie_error e={0};void *stream=(void *)(uintptr_t)1;
    /* Generic operand validation intentionally carries no workspace. */
    assert(lie_cuda_qwen4exp_dense_mm_validate(&w,m,k,x,y,0,stream,&e)==LIE_OK);
    assert(handles==0&&blas_calls==0);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,m,k,x,y,0,
        stream,(lie_cuda_span){0},LIE_CUDA_QMM_PREFILL,&e)==LIE_INVALID);
    assert(blas_calls==0);
    lie_cuda_ds4_dense_sizes z;
    assert(lie_cuda_ds4_dense_plan(m,n,k,w.type,0,&z,&e)==LIE_OK);
    lie_cuda_span loan={(void *)(uintptr_t)0x400000000ull,z.scratch_bytes-1u};
    assert(lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&w,m,k,x,y,0,
        stream,loan,LIE_CUDA_QMM_PREFILL,&e)==LIE_INVALID);
    ++loan.bytes;
    assert(lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&w,m,k,x,y,0,
        stream,loan,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(blas_calls==0);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,m,k,x,y,0,
        stream,loan,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(blas_calls==1);
    w.type=LIE_GGUF_Q4_0;w.encoded.bytes=(uint64_t)n*(k/32u)*18u;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,1,k,x,y,0,
        stream,(lie_cuda_span){0},LIE_CUDA_QMM_DECODE,&e)==LIE_OK&&q4_calls==1);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,1,k,x,y,0,
        stream,(lie_cuda_span){0},LIE_CUDA_QMM_PREFILL,&e)==LIE_OK&&q4_calls==2);
    assert(lie_cuda_ds4_dense_plan(m,n,k,LIE_GGUF_Q4_0,0,&z,&e)==LIE_OK);
    loan.bytes=z.scratch_bytes;
    assert(lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&w,m,k,x,y,0,
        stream,(lie_cuda_span){0},LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    lie_cuda_span bad=x;bad.bytes=1;
    assert(lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&w,m,k,bad,y,0,
        stream,(lie_cuda_span){0},LIE_CUDA_QMM_PREFILL,&e)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,m,k,x,y,0,
        stream,loan,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK&&blas_calls==2);
    return 0;
}
