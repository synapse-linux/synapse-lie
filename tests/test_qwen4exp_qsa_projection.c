/* SPDX-License-Identifier: MIT */
/* Real C projection composition/contracts, recorded enqueues: HOST ONLY. */
#include "../src/cuda_qwen4exp_attention.c"
#include "lie/cuda_q8_0_mm.h"
#include <assert.h>
static unsigned calls,packs,fail_at,guarded_calls;
static uint32_t widths[5],phases[5];
static lie_cuda_span targets[5];
static lie_status validate(const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,
    uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span guard,lie_error *e) {
    if(w->type!=LIE_GGUF_Q8_0)return LIE_INVALID;
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=m,.n=(uint32_t)w->dimensions[1],.k=(uint32_t)w->dimensions[0],
        .input_stride=stride,.output_f32=f32,.mode=LIE_CUDA_QMM_PREFILL,
        .stream=stream,.x=x,.weights=w->encoded,.output=y};
    lie_cuda_q8_0_mm_sizes z;
    return guard.data?lie_cuda_q8_0_mm_guard_validate(&a,guard,&z,e):
        lie_cuda_q8_0_mm_validate(&a,&z,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t m,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_error *e) {return validate(w,m,stride,x,y,f32,stream,(lie_cuda_span){0},e);}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t m,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_cuda_span guard,lie_error *e) {return validate(w,m,stride,x,y,f32,stream,guard,e);}
static lie_status enqueue(const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,
    uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span guard,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    assert(calls<5&&partials.data&&mode<=LIE_CUDA_QMM_PREFILL);
    widths[calls]=(uint32_t)w->dimensions[1];phases[calls]=mode;targets[calls]=y;
    ++calls;guarded_calls+=guard.data!=NULL;
    return calls==fail_at?LIE_BACKEND_FAILED:validate(w,m,stride,x,y,f32,stream,guard,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,lie_cuda_span x,
    lie_cuda_span y,uint32_t f32,void *stream,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return enqueue(w,m,stride,x,y,f32,stream,(lie_cuda_span){0},partials,mode,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,lie_cuda_span x,
    lie_cuda_span y,uint32_t f32,void *stream,lie_cuda_span guard,lie_cuda_span partials,
    uint32_t mode,lie_error *e) {return enqueue(w,m,stride,x,y,f32,stream,guard,partials,mode,e);}
lie_status lie_cuda_qwen4exp_attention_pack_enqueue(uint32_t rows,
    lie_cuda_span q,lie_cuda_span k,lie_cuda_span v,lie_cuda_span iq,lie_cuda_span ik,
    lie_cuda_span packed,lie_cuda_span guard,void *stream,lie_error *e) {
    (void)e;(void)guard;assert(rows&&q.data&&k.data&&v.data&&iq.data&&ik.data&&packed.data&&stream);
    ++packs;return LIE_OK;
}
static uintptr_t cursor;
static lie_cuda_span reserve(uint64_t bytes) {
    lie_cuda_span s={(void *)cursor,bytes};cursor+=(uintptr_t)((bytes+255u)&~UINT64_C(255))+256u;return s;
}
static lie_cuda_qwen4exp_attention_args descriptor(uint32_t rows,uint32_t mode,uint32_t guarded) {
    cursor=UINT64_C(0x10000000);
    lie_cuda_qwen4exp_attention_args a={.rows=rows,.mode=mode,.input_stride=2560,
        .stream=(void *)(uintptr_t)0x4000};
    lie_cuda_span bundle=reserve(UINT64_C(13952)*80*34);uint64_t offset=0;
    lie_cuda_qwen4exp_tensor_view *parts[]={&a.q,&a.k,&a.v,&a.index_q,&a.index_k};
    lie_cuda_span *outputs[]={&a.q_projection,&a.k_projection,&a.v_projection,
        &a.index_q_projection,&a.index_k_projection};
    const uint32_t columns[]={12288,512,512,512,128};
    for(unsigned i=0;i<5;++i) {
        uint64_t bytes=(uint64_t)columns[i]*80*34;
        *parts[i]=(lie_cuda_qwen4exp_tensor_view){.encoded={(void *)((uintptr_t)bundle.data+offset),bytes},
            .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={2560,columns[i]}};
        offset+=bytes;*outputs[i]=reserve((uint64_t)rows*columns[i]*2);
    }
    a.x=reserve((uint64_t)rows*2560*2);a.prep.projected=reserve((uint64_t)rows*13952*2);
    a.q8_partials=reserve(4);if(guarded)a.upstream_status=reserve(4);return a;
}
int main(void) {
    const uint32_t rows[]={1,1,17,2048},modes[]={LIE_CUDA_QMM_DECODE,LIE_CUDA_QMM_PREFILL,
        LIE_CUDA_QMM_PREFILL,LIE_CUDA_QMM_PREFILL};
    for(unsigned guard=0;guard<2;++guard)for(unsigned i=0;i<4;++i) {
        lie_cuda_qwen4exp_attention_args a=descriptor(rows[i],modes[i],guard);
        calls=packs=fail_at=guarded_calls=0;
        assert(projection_validate(&a,NULL)==LIE_OK&&projection_enqueue(&a,NULL)==LIE_OK);
        assert(calls==5&&packs==1&&guarded_calls==guard*5);
        a.projection_fused=1;calls=packs=guarded_calls=0;
        assert(projection_validate(&a,NULL)==LIE_OK&&projection_enqueue(&a,NULL)==LIE_OK);
        assert(calls==1&&!packs&&guarded_calls==guard&&widths[0]==13952&&phases[0]==modes[i]);
        assert(targets[0].data==a.prep.projected.data);
        a.q.packed_joint_q8_columns=13952u;
        a.q.packed_joint_q8_codes=reserve(UINT64_C(13952)*2560u);
        a.q.packed_joint_q8_scales=reserve(UINT64_C(13952)*80u*2u);
        lie_cuda_qwen4exp_tensor_view joined;
        assert(joint_projection(&a,&joined,NULL)==LIE_OK);
        assert(joined.packed_q8_codes.data==a.q.packed_joint_q8_codes.data&&
            joined.packed_q8_scales.data==a.q.packed_joint_q8_scales.data);
        a.q.packed_joint_q8_columns=13888u;
        assert(joint_projection(&a,&joined,NULL)==LIE_INVALID);
        a.q.packed_joint_q8_columns=0u;
        calls=packs=0;fail_at=1;
        assert(projection_enqueue(&a,NULL)==LIE_BACKEND_FAILED&&calls==1&&!packs);
        fail_at=0;
        lie_cuda_qwen4exp_attention_args bad=a;bad.projection_fused=2;
        assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.index_k.encoded.data=(void *)((uintptr_t)bad.index_k.encoded.data+16);
        assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.k.encoded.bytes+=16;assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.index_q.type=LIE_GGUF_F32;assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.prep.projected=a.q.encoded;assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.prep.projected.bytes--;assert(projection_validate(&bad,NULL)==LIE_INVALID);
        bad=a;bad.k.encoded.data=(void *)(UINTPTR_MAX-1u);assert(projection_validate(&bad,NULL)==LIE_INVALID);
        if(guard) {bad=a;bad.upstream_status=bad.prep.projected;assert(projection_validate(&bad,NULL)==LIE_INVALID);}
    }
    puts("QSA joint Q8: exact original adjacency, guarded/unguarded, M1 decode/prefill, M17/2048 and failure refusal PASS (HOST ONLY)");
    return 0;
}
