/* SPDX-License-Identifier: MIT */
/* Reuse the actual Spark storage fixture and recorded numerical stages. The
 * imported fixture main is uncalled; only its builders/contracts/stubs serve
 * this native-weight composition. No CPU forward or device address access. */
#define main spark_fixture_main
#include "test_attn_multi_storage_composition.c"
#undef main
#include "../src/cuda_qwen4exp_attention.c"
#include "lie/cuda_q8_0_mm.h"

static const lie_cuda_qwen4exp_attention_args *native;
static unsigned native_projections,native_pack;
lie_status lie_cuda_qwen4exp_dense_mm_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_error *e) {
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=rows,.n=(uint32_t)w->dimensions[1],.k=(uint32_t)w->dimensions[0],
        .input_stride=stride,.output_f32=f32,.stream=stream,.x=x,.output=y,.weights=w->encoded};
    assert(w->type==LIE_GGUF_Q8_0);lie_cuda_q8_0_mm_sizes z;
    return lie_cuda_q8_0_mm_validate(&a,&z,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_cuda_span g,lie_error *e) {
    if(!g.data||g.bytes<4)return LIE_INVALID;
    return lie_cuda_qwen4exp_dense_mm_validate(w,rows,stride,x,y,f32,stream,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(mode!=LIE_CUDA_QMM_DECODE||partials.data||partials.bytes)return LIE_INVALID;
    return lie_cuda_qwen4exp_dense_mm_validate(w,rows,stride,x,y,f32,stream,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,lie_cuda_span g,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(mode!=LIE_CUDA_QMM_DECODE||partials.data||partials.bytes)return LIE_INVALID;
    return lie_cuda_qwen4exp_dense_mm_guarded_validate(w,rows,stride,x,y,f32,stream,g,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    (void)partials;assert(mode==LIE_CUDA_QMM_DECODE);
    assert(lie_cuda_qwen4exp_dense_mm_validate(w,rows,stride,x,y,f32,stream,e)==LIE_OK);
    assert(x.data==native->x.data&&y.data==native->prep.projected.data);
    ++native_projections;return step(INPUT);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_cuda_span g,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(y.data==native->branch_output.data) {
        assert(g.data==native->gate.status.data&&mode==LIE_CUDA_QMM_DECODE);
        assert(lie_cuda_qwen4exp_dense_mm_validate(w,rows,stride,x,y,f32,stream,e)==LIE_OK);
        return step(OUTPUT);
    }
    assert(g.data==upstream.data);
    return lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(w,rows,stride,x,y,f32,stream,partials,mode,e);
}
lie_status lie_cuda_qwen4exp_attention_pack_enqueue(uint32_t rows,lie_cuda_span q,
    lie_cuda_span k,lie_cuda_span v,lie_cuda_span iq,lie_cuda_span ik,
    lie_cuda_span out,lie_cuda_span g,void *stream,lie_error *e) {
    (void)rows;(void)q;(void)k;(void)v;(void)iq;(void)ik;(void)out;(void)g;(void)stream;(void)e;
    ++native_pack;return LIE_OK;
}
static lie_cuda_qwen4exp_attention_args make_native(fixture *f) {
    const lie_cuda_attn_block_args *old=&f->a.attention;
    lie_cuda_qwen4exp_attention_args a={.abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_ABI,
        .struct_bytes=sizeof(a),.rows=6,.input_stride=2560,.mode=LIE_CUDA_QMM_DECODE,
        .stream=old->prep.stream,.x=old->input.x,.upstream_status=f->guard,
        .prep=old->prep,.index=old->index,.selection=old->selection,.attention=old->attention,
        .gate=old->gate,.branch_output=alloc(6*2560*2),.projection_fused=1};
    const uint32_t columns[]={12288,512,512,512,128};
    lie_cuda_qwen4exp_tensor_view *weights[]={&a.q,&a.k,&a.v,&a.index_q,&a.index_k};
    lie_cuda_span bundle=alloc(13952u*80u*34u);uint64_t offset=0;
    lie_cuda_span *projections[]={&a.q_projection,&a.k_projection,&a.v_projection,&a.index_q_projection,&a.index_k_projection};
    for(unsigned i=0;i<5;++i) {
        uint64_t bytes=(uint64_t)columns[i]*80u*34u;
        *weights[i]=(lie_cuda_qwen4exp_tensor_view){.encoded={(char*)bundle.data+offset,bytes},
            .rank=2,.type=LIE_GGUF_Q8_0,.dimensions={2560,columns[i]}};offset+=bytes;
        *projections[i]=alloc((size_t)6*columns[i]*2);
    }
    a.output=(lie_cuda_qwen4exp_tensor_view){.encoded=alloc(6144u/32u*34u*2560u),
        .rank=2,.type=LIE_GGUF_Q8_0,.dimensions={6144,2560}};
    return a;
}
int main(void) {
    fixture f;
    init(&f,8,2048,3,0,0,0);
    lie_cuda_qwen4exp_attention_args short_cohort=make_native(&f);
    lie_cuda_qwen4exp_attention_sizes short_sizes;
    assert(lie_cuda_qwen4exp_attention_multi_storage_validate(
        &short_cohort,&f.storage,&short_sizes,NULL)==LIE_OK);
    assert(!short_sizes.index.scores&&!short_sizes.selection.scores);
    short_cohort.index.scores=short_cohort.selection.scores=alloc(6*512*4);
    assert(lie_cuda_qwen4exp_attention_multi_storage_validate(
        &short_cohort,&f.storage,&short_sizes,NULL)==LIE_INVALID);

    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned streams=1;streams<=3;streams+=2) {
        init(&f,bits,8199,streams,0,0,0);
        lie_cuda_qwen4exp_attention_args a=make_native(&f);native=&a;
        lie_error e={0};lie_status st=lie_cuda_qwen4exp_attention_multi_storage_validate(&a,&f.storage,NULL,&e);
        if(st!=LIE_OK)fprintf(stderr,"Native multi admission: %d %s\n",st,e.message);
        assert(st==LIE_OK);
        prepare(&f,0);--expected_n;native_projections=native_pack=0;
        assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&a,&f.storage,&e)==LIE_OK);
        assert(calls==expected_n&&native_projections==1&&!native_pack);
        for(unsigned at=1;at<=expected_n;++at) {
            calls=0;fail_at=at;
            assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&a,&f.storage,&e)==LIE_BACKEND_FAILED&&calls==at);
        }
        fail_at=calls=0;
        lie_cuda_qwen4exp_attention_args bad=a;bad.branch_output=bad.gate.out;
        assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&bad,&f.storage,&e)==LIE_INVALID&&!calls);
        if(streams==3) {
            lie_row_pointer_loan saved=f.loans[2][6];
            f.loans[2][6]=(lie_row_pointer_loan){(uintptr_t)a.q.encoded.data,saved.bytes};
            assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&a,&f.storage,&e)==LIE_INVALID&&!calls);
            f.loans[2][6]=saved;
        }
        ++f.capacities[0];
        assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&a,&f.storage,&e)==LIE_INVALID&&!calls);
        --f.capacities[0];
        bad=a;bad.mode=LIE_CUDA_QMM_PREFILL;
        assert(lie_cuda_qwen4exp_attention_multi_storage_enqueue(&bad,&f.storage,&e)==LIE_INVALID&&!calls);
    }
    return 0;
}
