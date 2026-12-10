/* SPDX-License-Identifier: MIT */
/* Actual GDN composition and C validators; enqueue recording only, no forward. */
#define LIE_SPARK_GDN_TYPED_PREFILL 1
#include "../src/cuda_qwen4exp_gdn.c"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include <assert.h>
static unsigned calls,pack_calls,projection_calls,fail_call,typed_calls;
static unsigned events[16],widths[8],modes[8];
static lie_cuda_span targets[8];
lie_status lie_cuda_qwen4exp_dense_mm_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t m,uint32_t stride,lie_cuda_span x,lie_cuda_span output,
    uint32_t f32,void *stream,lie_error *e) {
    if(w->type==LIE_GGUF_F32) {
        lie_cuda_qwen4exp_scalar_mm_args a={.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
            .struct_bytes=sizeof(a),.m=m,.n=(uint32_t)w->dimensions[1],.k=(uint32_t)w->dimensions[0],
            .input_stride=stride,.output_f32=f32,.weight_type=w->type,.stream=stream,
            .x=x,.weights=w->encoded,.output=output};
        lie_cuda_qwen4exp_scalar_mm_sizes z;
        return lie_cuda_qwen4exp_scalar_mm_validate(&a,&z,e);
    }
    assert(w->type==LIE_GGUF_Q8_0);
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=m,.n=(uint32_t)w->dimensions[1],.k=(uint32_t)w->dimensions[0],
        .input_stride=stride,.output_f32=f32,.mode=m>16?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE,
        .stream=stream,.x=x,.weights=w->encoded,.output=output};
    lie_cuda_q8_0_mm_sizes z;return lie_cuda_q8_0_mm_validate(&a,&z,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    (void)partials;assert(m&&stride&&x.data&&!f32&&stream);
    events[calls++]=1;widths[projection_calls]=(unsigned)w->dimensions[1];
    modes[projection_calls]=mode;targets[projection_calls++]=output;
    if(calls==fail_call)return LIE_BACKEND_FAILED;
    return lie_cuda_qwen4exp_dense_mm_validate(w,m,stride,x,output,f32,stream,e);
}
lie_status lie_cuda_qwen4exp_gdn_pack_enqueue(uint32_t rows,
    lie_cuda_span in,lie_cuda_span out,void *stream,lie_error *e) {
    (void)e;assert(rows&&in.data&&out.data&&stream);++pack_calls;events[calls++]=2;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_pack_typed_enqueue(uint32_t rows,
    lie_cuda_span in,lie_cuda_span out,void *stream,lie_error *e) {
    return lie_cuda_qwen4exp_gdn_pack_enqueue(rows,in,out,stream,e);
}
lie_status lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *g,lie_cuda_span status,lie_error *e) {
    lie_cuda_gdn_sizes sizes;assert(lie_cuda_gdn_guard_validate(g,status,e)==LIE_OK);
    assert(lie_cuda_gdn_validate(g,&sizes,e)==LIE_OK);events[calls++]=3;return LIE_OK;
}
lie_status lie_cuda_gdn_typed_prefill_enqueue(const lie_cuda_gdn_args *g,
    lie_cuda_span status,lie_error *e) {
    assert(g->mode==LIE_GDN_PREFILL&&g->rows==LIE_GDN_TYPED_PREFILL_ROWS);
    assert(g->convention==LIE_GDN_GGUF_TILED&&g->buffers[LIE_GDN_PROJECTION].data==targets[0].data);
    assert(lie_cuda_gdn_guard_validate(g,status,e)==LIE_OK);
    ++typed_calls;events[calls++]=5;
    return calls==fail_call?LIE_BACKEND_FAILED:LIE_OK;
}
int lie_cuda_qwen4exp_gdn_status_or_async(void *stream,const void *state,
    uint64_t state_bytes,const void *conv,uint64_t conv_bytes,
    const void *last,uint64_t last_bytes,void *status) {
    assert(stream&&state&&state_bytes&&conv&&conv_bytes&&last&&last_bytes&&status);
    events[calls++]=4;return 0;
}
static uintptr_t cursor;
static lie_cuda_span reserve(uint64_t bytes) {
    lie_cuda_span s={(void *)cursor,bytes};cursor+=(uintptr_t)((bytes+255u)&~UINT64_C(255))+256u;return s;
}
static lie_cuda_qwen4exp_tensor_view weight(uint32_t type,uint64_t k,uint64_t n) {
    uint64_t bytes=type==LIE_GGUF_Q8_0?k/32u*34u*n:k*n*(type==LIE_GGUF_F32?4u:2u);
    return (lie_cuda_qwen4exp_tensor_view){.encoded=reserve(bytes),.type=type,.rank=n==1?1u:2u,.dimensions={k,n}};
}
static lie_cuda_qwen4exp_gdn_args descriptor(uint32_t rows,uint32_t mode,uint32_t native) {
    cursor=UINT64_C(0x10000000);
    lie_cuda_qwen4exp_gdn_args a={.abi_version=LIE_CUDA_QWEN4EXP_GDN_ABI,
        .struct_bytes=sizeof(a),.rows=rows,.input_stride=2560,.stream=(void *)(uintptr_t)0x4000};
    lie_cuda_span bundle=reserve(UINT64_C(16384)*80*34+96u*(native?2560u*4u:80u*34u));uint64_t offset=0;
    lie_cuda_qwen4exp_tensor_view *parts[]={&a.qkv,&a.gate,&a.beta,&a.alpha};
    const uint32_t columns[]={10240,6144,48,48};
    for(unsigned i=0;i<4;++i) {
        uint32_t type=i>=2&&native?LIE_GGUF_F32:LIE_GGUF_Q8_0;
        uint64_t bytes=(uint64_t)columns[i]*(type==LIE_GGUF_Q8_0?80u*34u:2560u*4u);
        *parts[i]=(lie_cuda_qwen4exp_tensor_view){.encoded={(void *)((uintptr_t)bundle.data+offset),bytes},
            .type=type,.rank=2,.dimensions={2560,columns[i]}};offset+=bytes;
    }
    a.convolution=weight(LIE_GGUF_BF16,4,10240);
    a.a_log=weight(LIE_GGUF_F32,48,1);a.dt_bias=weight(LIE_GGUF_F32,48,1);
    a.norm=weight(LIE_GGUF_BF16,128,1);a.output=weight(LIE_GGUF_Q8_0,6144,2560);
    a.x=reserve((uint64_t)rows*2560*2);a.projected=reserve((uint64_t)rows*16480*2);
    a.packed_projection=reserve((uint64_t)rows*16480*2);a.value_output=reserve((uint64_t)rows*6144*2);
    a.branch_output=reserve((uint64_t)rows*2560*2);a.status=reserve(4);a.q8_partials=reserve(4);
    a.gdn=(lie_cuda_gdn_args){.abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(a.gdn),
        .mode=mode,.rows=rows,.nk=16,.nv=48,.epsilon=1e-6f,
        .launch={LIE_CUDA_GDN_ABI,sizeof(lie_cuda_gdn_launch),48,0},.stream=a.stream};
    lie_cuda_gdn_args core=core_args(&a);lie_cuda_gdn_sizes layout;
    assert(lie_cuda_gdn_layout(&core,&layout,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)
        if(layout.bytes[i]&&!core.buffers[i].data)a.gdn.buffers[i]=reserve(layout.bytes[i]);
    return a;
}
int main(void) {
    lie_cuda_qwen4exp_gdn_args full=descriptor(LIE_GDN_TYPED_PREFILL_ROWS,LIE_GDN_PREFILL,1u);
    full.projection_fused=1u;
    full.gdn.convention=LIE_GDN_GGUF_TILED;
    assert(lie_cuda_qwen4exp_gdn_enqueue(&full,NULL)==LIE_OK);
    assert(calls==5&&projection_calls==3&&typed_calls==1&&!pack_calls);
    assert(events[0]==1&&events[1]==1&&events[2]==5&&events[3]==1&&events[4]==4);
    assert(widths[0]==16384&&widths[1]==96&&widths[2]==2560);
    assert(targets[0].data==full.projected.data&&targets[2].data==full.branch_output.data);
    calls=projection_calls=typed_calls=0;fail_call=3;
    assert(lie_cuda_qwen4exp_gdn_enqueue(&full,NULL)==LIE_BACKEND_FAILED);
    assert(calls==3&&projection_calls==2&&typed_calls==1&&!pack_calls);
    calls=projection_calls=typed_calls=fail_call=0;
    full.status.data=full.projected.data;
    assert(lie_cuda_qwen4exp_gdn_enqueue(&full,NULL)==LIE_INVALID&&!calls);
    const uint32_t rows[]={1,1,17},mode[]={LIE_GDN_DECODE,LIE_GDN_PREFILL,LIE_GDN_PREFILL};
    for(unsigned native=0;native<2;++native)for(unsigned i=0;i<3;++i) {
        lie_cuda_qwen4exp_gdn_args a=descriptor(rows[i],mode[i],native);lie_cuda_qwen4exp_gdn_sizes z;
        calls=pack_calls=projection_calls=fail_call=0;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&a,NULL)==LIE_OK);
        assert(calls==8&&projection_calls==5&&pack_calls==1);
        a.projection_fused=1;calls=pack_calls=projection_calls=0;
        assert(lie_cuda_qwen4exp_gdn_validate(&a,&z,NULL)==LIE_OK);
        assert(lie_cuda_qwen4exp_gdn_enqueue(&a,NULL)==LIE_OK);
        if(native) {
            assert(calls==6&&projection_calls==3&&pack_calls==1);
            assert(events[0]==1&&events[1]==1&&events[2]==2&&events[3]==3&&events[4]==1&&events[5]==4);
            assert(widths[0]==16384&&widths[1]==96&&widths[2]==2560);
            assert(targets[0].data==a.projected.data&&targets[2].data==a.branch_output.data);
        } else {
            assert(calls==4&&projection_calls==2&&!pack_calls);
            assert(events[0]==1&&events[1]==3&&events[2]==1&&events[3]==4);
            assert(widths[0]==16480&&widths[1]==2560);
            assert(targets[0].data==a.packed_projection.data&&targets[1].data==a.branch_output.data);
        }
        assert(modes[0]==mode[i]);
        const uint32_t joint_columns=native?16384u:16480u;
        a.qkv.packed_joint_q8_columns=joint_columns;
        a.qkv.packed_joint_q8_codes=reserve((uint64_t)joint_columns*2560u);
        a.qkv.packed_joint_q8_scales=reserve((uint64_t)joint_columns*80u*2u);
        lie_cuda_qwen4exp_tensor_view joined,rates;
        assert(joint_projection(&a,&joined,&rates,NULL)==LIE_OK);
        assert(joined.packed_q8_codes.data==a.qkv.packed_joint_q8_codes.data&&
            joined.packed_q8_scales.data==a.qkv.packed_joint_q8_scales.data);
        a.qkv.packed_joint_q8_columns=joint_columns-64u;
        assert(joint_projection(&a,&joined,&rates,NULL)==LIE_INVALID);
        a.qkv.packed_joint_q8_columns=0u;
        calls=pack_calls=projection_calls=0;fail_call=1;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&a,NULL)==LIE_BACKEND_FAILED&&calls==1&&!pack_calls);
        fail_call=0;calls=0;lie_cuda_qwen4exp_gdn_args bad=a;bad.projection_fused=2;
        memset(&z,0xa5,sizeof(z));lie_cuda_qwen4exp_gdn_sizes unchanged=z;
        assert(lie_cuda_qwen4exp_gdn_validate(&bad,&z,NULL)==LIE_INVALID&&!memcmp(&z,&unchanged,sizeof(z)));
        bad=a;bad.gate.encoded.data=(void *)((uintptr_t)bad.gate.encoded.data+16);
        assert(lie_cuda_qwen4exp_gdn_enqueue(&bad,NULL)==LIE_INVALID&&!calls);
        bad=a;bad.qkv.encoded.bytes+=16;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&bad,NULL)==LIE_INVALID&&!calls);
        bad=a;bad.beta.type=LIE_GGUF_F16;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&bad,NULL)==LIE_INVALID&&!calls);
        bad=a;bad.packed_projection=a.qkv.encoded;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&bad,NULL)==LIE_INVALID&&!calls);
        bad=a;bad.abi_version=3;
        assert(lie_cuda_qwen4exp_gdn_enqueue(&bad,NULL)==LIE_INVALID&&!calls);
    }
    puts("Joint GDN Q8 projection: exact adjacency, explicit phase, direct packed output, homogeneous/two-typed paths and preflight failure PASS (HOST ONLY)");
    return 0;
}
