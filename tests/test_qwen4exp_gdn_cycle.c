/* SPDX-License-Identifier: MIT */
/* Native GGUF projection adapter over the retained Spark GDN owner. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#define main gdn_cycle_fixture_main
#define prepare gdn_cycle_fixture_prepare
#include "test_gdn_cycle.c"
#undef prepare
#undef main
#include "../src/cuda_qwen4exp_gdn.c"
#define overlap gdn_cycle_outer_overlap
#include "../src/cuda_qwen4exp_gdn_cycle.c"
#undef overlap
#include "lie/cuda_q8_0_mm.h"

static unsigned dense_calls,pack_calls;
static lie_status dense_validate(const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,
    uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(!w||w->type!=LIE_GGUF_Q8_0||w->rank!=2||f32||!stream||
       mode!=LIE_CUDA_QMM_DECODE||partials.data||partials.bytes)return LIE_INVALID;
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes=sizeof(a),.m=rows,.n=(uint32_t)w->dimensions[1],
        .k=(uint32_t)w->dimensions[0],.input_stride=stride,.mode=mode,
        .stream=stream,.x=x,.weights=w->encoded,.output=y};
    lie_cuda_q8_0_mm_sizes z;return lie_cuda_q8_0_mm_validate(&a,&z,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    return dense_validate(w,rows,stride,x,y,f32,stream,partials,mode,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,lie_cuda_span guard,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(!guard.data||guard.bytes!=4u)return LIE_INVALID;
    return dense_validate(w,rows,stride,x,y,f32,stream,partials,mode,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    lie_status s=dense_validate(w,rows,stride,x,y,f32,stream,partials,mode,e);
    if(s==LIE_OK)++dense_calls;
    return s;
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f32,void *stream,lie_cuda_span guard,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    if(!guard.data||guard.bytes!=4u)return LIE_INVALID;
    return lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
        w,rows,stride,x,y,f32,stream,partials,mode,e);
}
lie_status lie_cuda_qwen4exp_gdn_pack_enqueue(uint32_t rows,lie_cuda_span in,
    lie_cuda_span out,void *stream,lie_error *e) {
    (void)e;
    if(!rows||!in.data||!out.data||!stream)return LIE_INVALID;
    ++pack_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_pack_typed_enqueue(uint32_t rows,lie_cuda_span in,
    lie_cuda_span out,void *stream,lie_error *e) {
    return lie_cuda_qwen4exp_gdn_pack_enqueue(rows,in,out,stream,e);
}
static lie_cuda_qwen4exp_tensor_view q8(uint64_t k,uint64_t n,unsigned slot) {
    uint64_t bytes=n*(k/32u)*34u;
    return (lie_cuda_qwen4exp_tensor_view){.encoded=memory(11,slot,bytes),
        .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={k,n}};
}
static lie_cuda_qwen4exp_gdn_cycle_args native_args(unsigned layer) {
    const uint32_t rows=6;
    lie_cuda_qwen4exp_gdn_cycle_args a={.abi_version=LIE_CUDA_QWEN4EXP_GDN_CYCLE_ABI,
        .struct_bytes=sizeof(a),.weights=weights(48),
        .output=q8(6144,2560,5),.branch_output=memory(12,layer+2,(uint64_t)rows*2560u*2u)};
    a.projection=(lie_cuda_qwen4exp_gdn_projection_args){
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_PROJECTION_ABI,
        .struct_bytes=sizeof(a.projection),.rows=rows,.input_stride=2560,
        .mode=LIE_CUDA_QMM_DECODE,.stream=(void *)16,
        .qkv=q8(2560,10240,0),.gate=q8(2560,6144,1),
        .beta=q8(2560,48,2),.alpha=q8(2560,48,3),
        .x=memory(12,4u+layer,(uint64_t)rows*2560u*2u),
        .projected=memory(12,1,(uint64_t)rows*16480u*2u)};
    return a;
}
int main(void) {
    fixture f;create(&f,48);begin(&f,0);
    dense_calls=pack_calls=numerical_calls=0;fail_stage=UINT_MAX;
    /* Whole-decoder preflight inspects future layers without consuming them. */
    lie_cuda_qwen4exp_gdn_cycle_args future=native_args(1);
    assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,1,&future,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_gdn_cycle_enqueue(f.cycle,f.ticket,1,&future,NULL)==LIE_INVALID);
    assert(!dense_calls&&!pack_calls&&!numerical_calls&&!status(&f).layers_attempted);
    for(uint32_t layer=0;layer<2;++layer) {
        lie_cuda_qwen4exp_gdn_cycle_args a=native_args(layer);
        lie_cuda_span enclosing=memory(13,layer,(uint64_t)6u*2560u*2u);
        a.extra_outer=&enclosing;a.extra_outer_count=1u;
        lie_error error={0};
        unsigned dense_before=dense_calls,pack_before=pack_calls,numeric_before=numerical_calls;
        uint32_t attempted_before=status(&f).layers_attempted;
        lie_status admitted=lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,&error);
        if(admitted!=LIE_OK)fprintf(stderr,"native GDN preflight: %u %s\\n",admitted,error.message);
        assert(admitted==LIE_OK);
        assert(dense_calls==dense_before&&pack_calls==pack_before&&
            numerical_calls==numeric_before&&status(&f).layers_attempted==attempted_before);
        lie_cuda_span saved_enclosing=enclosing;
        enclosing=f.state[1][0];
        assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,&error)==LIE_INVALID);
        enclosing=saved_enclosing;
        assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,&error)==LIE_OK);
        lie_cuda_qwen4exp_gdn_cycle_args malformed=a;
        malformed.extra_outer=NULL;
        assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&malformed,&error)==LIE_INVALID);
        lie_cuda_span source_x=a.projection.x;
        a.projection.x=f.state[1][0];
        assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,&error)==LIE_INVALID);
        a.projection.x=source_x;
        if(f.arena.data) {
            a.projection.x=(lie_cuda_span){f.arena.data,(uint64_t)6u*2560u*2u};
            assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,&error)==LIE_INVALID);
            a.projection.x=source_x;
        }
        assert(dense_calls==dense_before&&pack_calls==pack_before&&
            numerical_calls==numeric_before&&status(&f).layers_attempted==attempted_before);
        lie_cuda_qwen4exp_gdn_cycle_args bad=a;
        bad.projection.packed_projection=memory(12,7,16);
        assert(lie_cuda_qwen4exp_gdn_cycle_enqueue(f.cycle,f.ticket,layer,&bad,&error)==LIE_INVALID);
        assert(dense_calls==dense_before&&pack_calls==pack_before&&
            numerical_calls==numeric_before&&status(&f).layers_attempted==attempted_before);
        assert(lie_cuda_qwen4exp_gdn_cycle_enqueue(f.cycle,f.ticket,layer,&a,&error)==LIE_OK);
        assert(dense_calls==(layer+1u)*5u&&pack_calls==layer+1u);
        assert(numerical_calls==(layer+1u)*3u&&status(&f).layers_attempted==layer+1u);
        /* Suffix preflight may inspect a prefix layer already submitted. */
        assert(lie_cuda_qwen4exp_gdn_cycle_validate(f.cycle,f.ticket,layer,&a,NULL)==LIE_OK);
        assert(lie_cuda_qwen4exp_gdn_cycle_enqueue(f.cycle,f.ticket,layer,&a,NULL)==LIE_INVALID);
        assert(numerical_calls==(layer+1u)*3u&&status(&f).layers_attempted==layer+1u);
    }
    finish(&f,LIE_PENDING_EXECUTED);
    int32_t kept[]={1,2,0};lie_cuda_gdn_cycle_commit commit;
    assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,kept,3,&commit,NULL)==LIE_OK);
    assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_OK);
    assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),NULL)==LIE_OK);
    uint32_t done=0;assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK&&done);
    destroy(&f);
    puts("Native Q8 GDN projection through retained Spark pending cycle: preflight, two layers, completion and accepted convolution PASS (HOST ONLY)");
    return 0;
}
