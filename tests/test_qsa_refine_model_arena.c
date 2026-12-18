/* SPDX-License-Identifier: MIT */
/* Actual C17 model planner/admission over opaque addresses; no GPU/forward. */
#include "lie/cuda_qwen4exp_attention.h"
#include "cuda_qsa_refine_arena.h"
#include "cuda_qsa_prefill_variants.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/gguf.h"
#include "attn_block_fixture.h"
#include <stdio.h>
#include <string.h>
static uintptr_t next;
static lie_cuda_span loan(size_t n) {
    if(!n)return (lie_cuda_span){0};
    uintptr_t p=next;next+=(n+4095u)/4096u*4096u+4096u;
    return (lie_cuda_span){(void*)p,n};
}
lie_status lie_cuda_qwen4exp_dense_mm_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_error *e) {
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=rows,.n=(uint32_t)w->dimensions[1],.k=(uint32_t)w->dimensions[0],
        .input_stride=stride,.output_f32=f32,.stream=stream,.x=x,.output=y,.weights=w->encoded};
    lie_cuda_q8_0_mm_sizes z;
    return lie_cuda_q8_0_mm_validate(&a,&z,e);
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(const lie_cuda_qwen4exp_tensor_view *w,
    uint32_t rows,uint32_t stride,lie_cuda_span x,lie_cuda_span y,uint32_t f32,
    void *stream,lie_cuda_span guard,lie_error *e) {
    if(!guard.data||guard.bytes<4u)return LIE_INVALID;
    return lie_cuda_qwen4exp_dense_mm_validate(w,rows,stride,x,y,f32,stream,e);
}
static lie_cuda_qwen4exp_attention_args descriptor(unsigned rows,unsigned context,
    unsigned capacity,unsigned mode,unsigned refine) {
    next=UINT64_C(0x100000000);
    lie_cuda_attn_block_args old=lie_test_attn_block_make(rows,capacity,mode,8u,0u,(void*)4,loan);
    lie_cuda_qwen4exp_attention_args a={.abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_ABI,
        .struct_bytes=sizeof(a),.refine_prefill=refine,.rows=rows,.input_stride=2560,.mode=mode,.stream=(void*)4,
        .x=loan((size_t)rows*2560u*2u),.prep=old.prep,.index=old.index,
        .selection=old.selection,.attention=old.attention,.gate=old.gate,
        .branch_output=loan((size_t)rows*2560u*2u)};
    a.prep.context=a.index.context=a.selection.context=a.attention.context=context;
    const unsigned cols[]={12288,512,512,512,128};
    lie_cuda_qwen4exp_tensor_view *weights[]={&a.q,&a.k,&a.v,&a.index_q,&a.index_k};
    lie_cuda_span *outputs[]={&a.q_projection,&a.k_projection,&a.v_projection,&a.index_q_projection,&a.index_k_projection};
    for(unsigned i=0;i<5u;++i) {
        *weights[i]=(lie_cuda_qwen4exp_tensor_view){.rank=2,.type=LIE_GGUF_Q8_0,
            .dimensions={2560,cols[i]},.encoded=loan((size_t)80u*34u*cols[i])};
        *outputs[i]=loan((size_t)rows*cols[i]*2u);
    }
    a.output=(lie_cuda_qwen4exp_tensor_view){.rank=2,.type=LIE_GGUF_Q8_0,
        .dimensions={6144,2560},.encoded=loan(192u*34u*2560u)};
    a.tile_rows=rows<256u?rows:256u;a.tile_control=loan(8u);
    a.index.rows=a.selection.rows=a.attention.rows=a.tile_rows;
    a.index.position=a.selection.position=a.attention.position=(lie_cuda_span){a.tile_control.data,4u};
    a.gate.upstream_status=(lie_cuda_span){(uint8_t*)a.tile_control.data+4u,4u};
    lie_cuda_qwen4exp_attention_sizes z;lie_error e={0};
    assert(lie_cuda_qwen4exp_attention_plan(&a,&z,&e)==LIE_OK);
    a.index.scores=a.selection.scores=loan(z.index.scores);
    return a;
}
void lie_test_qsa_phase_binding(uint32_t slots,uint32_t native,uint32_t refine);
static void check_serial_windows(unsigned native) {
    /* Hold the prefix constant. The three short calls have the lengths of
     * the observed service tails, without importing private prompt tokens. */
    const unsigned start=233472u,capacity=262144u;
    const unsigned rows[]={532u,1220u,1884u,2048u};
    const unsigned full_tiles[]={2u,4u,7u,8u};
    const uint64_t scores=256u*65536u*4u;
    for(unsigned slots=0;slots<=9u;++slots) {
        int enabled=slots==1u;
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
        enabled=slots>=1u&&slots<=8u;
#endif
        unsigned mask=lie_cuda_qsa_native_prefill_variants(12,1,48,slots,8,256,capacity);
        unsigned deep=lie_cuda_qsa_refine_geometry(slots,8,256,capacity);
        assert(mask==(enabled?native:0u)&&deep==(unsigned)enabled);
        assert(!lie_cuda_qsa_window_variants(LIE_CUDA_QMM_DECODE,mask,deep));
        if(!slots||slots>8u)continue;
        lie_test_qsa_phase_binding(slots,mask,deep);
        const unsigned pp=lie_cuda_qsa_window_variants(LIE_CUDA_QMM_PREFILL,mask,deep);
        assert(pp==(enabled?(native|LIE_CUDA_QWEN4EXP_QSA_REFINE):0u));
        for(unsigned j=0;j<sizeof(rows)/sizeof(*rows);j++) {
            unsigned n=rows[j],eligible=0;
            lie_cuda_qwen4exp_attention_args a=descriptor(n,start+n,capacity,LIE_CUDA_QMM_PREFILL,pp);
            assert(lie_cuda_qwen4exp_attention_validate(&a,NULL,NULL)==LIE_OK);
            for(unsigned at=0;at<n;at+=256u) {
                unsigned tile=n-at<256u?n-at:256u;
                eligible+=(pp&LIE_CUDA_QWEN4EXP_QSA_REFINE)&&
                    lie_cuda_qsa_refine_prefill_regime(a.mode,tile,start+at+tile,capacity);
            }
            assert(eligible==(enabled?full_tiles[j]:0u));
            assert(a.index.scores.bytes==scores+(enabled?scores+256u*(8192u+12u):0u));
            /* The runtime can replan without the refinement tail on pressure. */
            a=descriptor(n,start+n,capacity,LIE_CUDA_QMM_PREFILL,
                lie_cuda_qsa_window_variants(LIE_CUDA_QMM_PREFILL,mask,0u));
            assert(a.index.scores.bytes==scores);
            assert(lie_cuda_qwen4exp_attention_validate(&a,NULL,NULL)==LIE_OK);
        }
    }
    assert(!lie_cuda_qsa_refine_geometry(1,4,256,capacity));
    assert(!lie_cuda_qsa_refine_geometry(1,8,128,capacity));
    assert(!lie_cuda_qsa_refine_geometry(1,8,256,131327u));
    assert(lie_cuda_qsa_refine_geometry(1,8,256,131328u));
    assert(!lie_cuda_qsa_refine_geometry(1,8,256,capacity+1u));
}
int main(void) {
    (void)lie_test_attn_block_spans; /* Other consumers use this shared helper. */
    unsigned cases=0,defects=0;
    const unsigned contexts[]={2048u,98048u,98304u,114688u,129024u,131072u,133120u,196608u,260096u,262144u};
    for(unsigned mode=0;mode<=1u;++mode)for(unsigned c=0;c<sizeof(contexts)/sizeof(contexts[0]);++c)
    for(unsigned physical=0;physical<2u;++physical) {
        if(physical&&contexts[c]>131072u)continue;
        unsigned capacity=(contexts[c]+8191u)/8192u*8192u;
        /* Saved canonical128K benchmark capacity includes TG32 plus one
         * frontier slot. Its32777-word pitch must be charged without rounding
         * the requested capacity or borrowing beyond the real score arena. */
        if(physical)capacity=131105u;
        lie_cuda_qwen4exp_attention_args a=descriptor(2048u,contexts[c],capacity,mode, mode==LIE_CUDA_QMM_PREFILL);
        lie_cuda_qwen4exp_attention_sizes z;lie_error e={0};
        lie_status rc=lie_cuda_qwen4exp_attention_validate(&a,&z,&e);
        if(rc!=LIE_OK)fprintf(stderr,"model arena %u/%u: %d %s\n",mode,contexts[c],rc,e.message);
        assert(rc==LIE_OK);
        uint64_t logical=(uint64_t)256u*((capacity+3u)/4u)*4u;
        int selected=lie_cuda_qsa_refine_prefill_regime(mode,256u,contexts[c],capacity);
        assert(z.index.scores==logical+(selected?logical+256u*(8192u+12u):0u));
        ++cases;
    }
    /* Partial final tile: prior full tile reaches196608 and still owns a tail. */
    lie_cuda_qwen4exp_attention_args partial=descriptor(2049u,196609u,204800u,LIE_CUDA_QMM_PREFILL,1u);
    assert(lie_cuda_qwen4exp_attention_validate(&partial,NULL,NULL)==LIE_OK);
    uint64_t full=0;assert(lie_cuda_qsa_refine_arena_layout(&partial.index,&partial.selection,&full,NULL)==LIE_OK);
    assert(partial.index.scores.bytes==full);++cases;
    const uint64_t generic_bytes=(uint64_t)256u*65536u*4u;
    lie_cuda_qwen4exp_attention_args generic=descriptor(2048u,260096u,262144u,LIE_CUDA_QMM_PREFILL,0u);
    assert(lie_cuda_qwen4exp_attention_validate(&generic,NULL,NULL)==LIE_OK);
    assert(generic.index.scores.bytes==generic_bytes);
    ++cases;
    lie_cuda_qwen4exp_attention_args unaligned=descriptor(2048u,260097u,262144u,LIE_CUDA_QMM_PREFILL,1u);
    assert(lie_cuda_qwen4exp_attention_validate(&unaligned,NULL,NULL)==LIE_OK);
    assert(unaligned.index.scores.bytes==generic_bytes);
    ++cases;
    lie_cuda_qwen4exp_attention_args decode=descriptor(2048u,260096u,262144u,LIE_CUDA_QMM_DECODE,0u);
    decode.refine_prefill=1u;
    lie_cuda_qwen4exp_attention_sizes rejected;
    assert(lie_cuda_qwen4exp_attention_plan(&decode,&rejected,NULL)!=LIE_OK);
    ++defects;
    const unsigned native=LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE|
        LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT;
    assert(lie_cuda_qsa_native_prefill_variants(12,1,48,1,8,256,131072)==native);
    assert(lie_cuda_qsa_native_prefill_variants(12,1,48,1,8,256,65536)==
        LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE);
    assert(!lie_cuda_qsa_native_prefill_variants(12,0,48,1,8,256,131072));
    assert(!lie_cuda_qsa_native_prefill_variants(12,1,47,1,8,256,131072));
    check_serial_windows(native);
    assert(!lie_cuda_qsa_native_prefill_variants(12,1,48,1,16,256,131072));
    assert(!lie_cuda_qsa_native_prefill_variants(12,1,48,1,8,128,131072));
    assert(!lie_cuda_qsa_native_prefill_variants(12,1,48,1,8,256,262145));
    assert(!lie_cuda_qsa_fullwarp_width(256,32512,2048));
    assert(lie_cuda_qsa_fullwarp_width(256,32768,2048)==16);
    assert(lie_cuda_qsa_fullwarp_width(256,98048,2048)==16);
    assert(lie_cuda_qsa_fullwarp_width(256,98304,2048)==32);
    assert(lie_cuda_qsa_fullwarp_width(256,131072,2048)==32);
    assert(!lie_cuda_qsa_fullwarp_width(256,131328,2048));
    assert(!lie_cuda_qsa_fullwarp_width(255,131072,2048));
    assert(!lie_cuda_qsa_register_select(256,65536,4,2048));
    assert(lie_cuda_qsa_register_select(256,65792,4,2048));
    assert(lie_cuda_qsa_register_select(256,131072,4,2048));
    assert(!lie_cuda_qsa_register_select(256,131071,4,2048));
    assert(!lie_cuda_qsa_register_select(256,131328,4,2048));
    assert(!lie_cuda_qsa_register_select(256,131072,8,2048));
    lie_cuda_qwen4exp_attention_args mid=descriptor(2048u,131072u,262144u,LIE_CUDA_QMM_PREFILL,native);
    assert(mid.index.scores.bytes==generic_bytes);
    assert(lie_cuda_qwen4exp_attention_validate(&mid,NULL,NULL)==LIE_OK);
    ++cases;
    mid.qsa_prefill_variants|=8u;
    assert(lie_cuda_qwen4exp_attention_plan(&mid,&rejected,NULL)==LIE_INVALID);
    ++defects;
    decode.qsa_prefill_variants=native;
    assert(lie_cuda_qwen4exp_attention_plan(&decode,&rejected,NULL)==LIE_INVALID);
    ++defects;
    for(unsigned bad=0;bad<9u;++bad) {
        lie_cuda_qwen4exp_attention_args a=descriptor(2048u,260096u,262144u,LIE_CUDA_QMM_PREFILL,1u);
        uint64_t logical=(uint64_t)256u*65536u*4u;
        lie_cuda_span tail={(uint8_t*)a.index.scores.data+logical+4u,4u};
        if(bad==0)a.index.scores.bytes=a.selection.scores.bytes=logical;
        if(bad==1){--a.index.scores.bytes;a.selection.scores=a.index.scores;}
        if(bad==2)a.upstream_status=tail;
        if(bad==3)a.q_projection=(lie_cuda_span){tail.data,a.q_projection.bytes};
        if(bad==4)a.prep.q_scale=(lie_cuda_span){tail.data,a.prep.q_scale.bytes};
        if(bad==5)a.q.encoded=(lie_cuda_span){tail.data,a.q.encoded.bytes};
        if(bad==6)a.branch_output=(lie_cuda_span){tail.data,a.branch_output.bytes};
        if(bad==7)a.q8_partials=tail;
        if(bad==8)a.selection.scores.bytes-=4u;
        assert(lie_cuda_qwen4exp_attention_validate(&a,NULL,NULL)!=LIE_OK);
        ++defects;
    }
    printf("Native QSA model arena: %u phase/context/partial-tail cases, %u admission defects; opaque CPU loans only\n",cases,defects);
    return 0;
}
