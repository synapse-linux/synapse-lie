/* SPDX-License-Identifier: MIT */
/* Actual C17 dense dispatch with inert device leaves. No model forward. */
#define main unused_native_fixture_main
#define lie_cuda_qwen4exp_scalar_mm_enqueue unused_native_submit
#define lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue unused_native_ds4_submit
#include "test_qwen4exp_native_dense_contract.c"
#undef main
#undef lie_cuda_qwen4exp_scalar_mm_enqueue
#undef lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue
#include "cuda_native_f32_decode.h"
#include "cuda_native_f32_exact_internal.h"
#include <stdio.h>
static unsigned queries,exact_calls,raw_calls,denied,bad_compact;
static lie_status injected;
lie_status lie_cuda_qwen4exp_weights_native_f32_exact(
    const lie_cuda_qwen4exp_tensor_view *v,lie_cuda_span *out,lie_error *e) {
    (void)e;assert(v->owner&&v->source);++queries;
    *out=denied?(lie_cuda_span){0}:(lie_cuda_span){
        (void *)(uintptr_t)UINT64_C(0x600000000),v->dimensions[1]*v->dimensions[0]*2u};
    if(bad_compact)--out->bytes;
    return LIE_OK;
}
lie_status lie_cuda_native_f32_exact_enqueue_validated(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_cuda_span compact,lie_error *e) {
    assert(lie_native_f32_decode_shape(a)&&compact.data);++exact_calls;
    if(injected&&e)snprintf(e->message,sizeof(e->message),"injected exact submit");
    return injected;
}
lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes z;++raw_calls;
    return lie_cuda_qwen4exp_scalar_mm_validate(a,&z,e);
}
lie_status lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_scalar_mm_enqueue(a,e);
}
static lie_status dispatch(unsigned n,unsigned rows,unsigned mode,unsigned f32,unsigned defect,
    lie_qwen4exp_dispatch_profile *p,lie_error *e) {
    const lie_gguf_tensor_info info={.type=LIE_GGUF_F32,.rank=2u,.dimensions={2560u,n},
        .data_bytes=(uint64_t)n*2560u*4u};
    const lie_qwen4exp_tensor source={.index=7u,.info=&info};
    lie_cuda_qwen4exp_tensor_view w={.type=LIE_GGUF_F32,.rank=2u,.dimensions={2560u,n},
        .encoded={(void *)(uintptr_t)UINT64_C(0x100000000),info.data_bytes},
        .owner=(void *)(uintptr_t)1u,.source=&source,.profile=p};
    lie_cuda_span x={(void *)(uintptr_t)UINT64_C(0x200000000),(uint64_t)rows*2560u*2u};
    lie_cuda_span y={(void *)(uintptr_t)UINT64_C(0x300000000),(uint64_t)rows*n*(f32?4u:2u)};
    if(defect==1u)--y.bytes;
    if(defect==2u)--x.bytes;
    if(defect==3u)--w.encoded.bytes;
    if(defect==4u)y.data=x.data;
    if(defect==5u)w.owner=NULL;
    return lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,rows,2560u,x,y,f32,
        (void *)(uintptr_t)1u,(lie_cuda_span){0},mode,e);
}
int main(void) {
    for(unsigned shape=0;shape<2u;++shape)for(unsigned f32=0;f32<2u;++f32) {
        const unsigned n=shape?96u:512u;lie_qwen4exp_dispatch_profile p={0};lie_error e={{0}};
        const unsigned admitted=lie_native_f32_decode_enabled()&&((n==512u&&f32)||(n==96u&&!f32));
        const unsigned q=queries,x=exact_calls;
        assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,0u,&p,&e)==LIE_OK);
        assert(p.count==1u&&p.bins[0].key[5]==(admitted?
            LIE_Q4_PATH_NATIVE_F32_EXACT_BF16_DECODE:LIE_Q4_PATH_F32_DS4));
        assert(queries==q+admitted&&exact_calls==x+admitted);
        for(unsigned defect=1;defect<5u;++defect) {
            const unsigned calls=exact_calls+raw_calls;p=(lie_qwen4exp_dispatch_profile){0};
            assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,defect,&p,&e)==LIE_INVALID);
            assert(!p.count&&exact_calls+raw_calls==calls);
        }
        const unsigned before=queries;
        p=(lie_qwen4exp_dispatch_profile){0};
        assert(dispatch(n,1u,LIE_CUDA_QMM_PREFILL,f32,0u,&p,&e)==LIE_OK&&queries==before);
        assert(p.count==1u&&p.bins[0].key[5]!=LIE_Q4_PATH_NATIVE_F32_EXACT_BF16_DECODE);
        p=(lie_qwen4exp_dispatch_profile){0};
        assert(dispatch(n,2u,LIE_CUDA_QMM_DECODE,f32,0u,&p,&e)==LIE_OK&&queries==before);
        p=(lie_qwen4exp_dispatch_profile){0};
        assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,5u,&p,&e)==LIE_OK&&queries==before);
        if(admitted) {
            denied=1u;p=(lie_qwen4exp_dispatch_profile){0};
            assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,0u,&p,&e)==LIE_OK);
            assert(p.count==1u&&p.bins[0].key[5]==LIE_Q4_PATH_F32_DS4);denied=0u;
            injected=LIE_BACKEND_FAILED;p=(lie_qwen4exp_dispatch_profile){0};const unsigned raw=raw_calls;
            assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,0u,&p,&e)==LIE_BACKEND_FAILED);
            assert(!p.count&&raw_calls==raw&&!strcmp(e.message,"injected exact submit"));injected=LIE_OK;
            bad_compact=1u;
            assert(dispatch(n,1u,LIE_CUDA_QMM_DECODE,f32,0u,&p,&e)==LIE_INVALID&&raw_calls==raw);
            bad_compact=0u;
        }
    }
    printf("Native FP32 exact dispatch=%u: measured outputs only, phase/row/output fallback and no submit retry PASS (HOST ONLY)\n",lie_native_f32_decode_enabled());
    return 0;
}
