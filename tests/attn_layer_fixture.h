/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_ATTN_LAYER_FIXTURE_H
#define LIE_TEST_ATTN_LAYER_FIXTURE_H
#include "attn_block_fixture.h"
#include "lie/cuda_attn_layer.h"
static lie_cuda_attn_layer_args lie_test_attn_layer_make_modes(unsigned rows,unsigned cap,unsigned mode,unsigned moe_mode,unsigned bits,unsigned rope,void *stream,lie_cuda_span (*alloc)(size_t)) {
    lie_error e={0};lie_cuda_attn_layer_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.attention=lie_test_attn_block_make(rows,cap,mode,bits,rope,stream,alloc);
    a.attention_hc=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_args),.rows=rows,.dims=2560,.streams=4,.low=320,.has_inject=1,.prefill=mode,.epsilon=1e-6f,.stream=stream};a.mlp_hc=a.attention_hc;
    lie_cuda_hc_sizes hs;assert(lie_cuda_hc_layout(&a.attention_hc,&hs,&e)==LIE_OK);
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { a.attention_hc.buffers[i]=alloc(hs.bytes[i]);a.mlp_hc.buffers[i]=alloc(hs.bytes[i]); }
    a.attention.input.x=a.attention_hc.buffers[LIE_HC_MIXED];a.attention.input.sums=a.attention_hc.buffers[LIE_HC_MIX_SUMS];a.attention.input.input_stride=2560;
    a.moe=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(a.moe),.dims=2560,.width=640,.input_stride=2560,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=11,.experts=513,.prefill=moe_mode,.stream=stream},
        .launch={1,sizeof(lie_cuda_expert_launch),128,128,0},.x=a.mlp_hc.buffers[LIE_HC_MIXED]};
    lie_cuda_moe_sizes ms;assert(lie_cuda_moe_pairs_layout(&a.moe,&ms,&e)==LIE_OK);
    a.moe.router=alloc(ms.router);a.moe.gate_up=alloc(ms.gate_up);a.moe.down=alloc(ms.down);a.moe.logits=alloc(ms.logits);a.moe.weights=alloc(ms.weights);a.moe.act=alloc(ms.act);a.moe.pair_output=alloc(ms.pair_output);
    a.moe.plan.picks=alloc(ms.plan.picks_bytes);a.moe.plan.members=alloc(ms.plan.members_bytes);a.moe.plan.items=alloc(ms.plan.items_bytes);a.moe.plan.counts=alloc(ms.plan.counts_bytes);a.moe.plan.rank=alloc(ms.plan.rank_bytes);a.moe.plan.hist=alloc(ms.plan.hist_bytes);
    a.input=alloc(hs.bytes[LIE_HC_H]);a.output=alloc(hs.bytes[LIE_HC_H]);a.output_pss=alloc(hs.bytes[LIE_HC_PSS]);a.status=alloc(4);return a;
}
static inline lie_cuda_attn_layer_args lie_test_attn_layer_make(unsigned rows,unsigned cap,unsigned mode,unsigned bits,unsigned rope,void *stream,lie_cuda_span (*alloc)(size_t)) {
    return lie_test_attn_layer_make_modes(rows,cap,mode,mode,bits,rope,stream,alloc);
}
static void lie_test_attn_layer_spans(lie_cuda_attn_layer_args *a,lie_cuda_span **p) {
    unsigned n=0;for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { p[n++]=&a->attention_hc.buffers[i];p[n++]=&a->mlp_hc.buffers[i]; }
    lie_cuda_span *b[45];lie_test_attn_block_spans(&a->attention,b);for(unsigned i=0;i<45;++i) if(i!=35&&i!=39)p[n++]=b[i];
    lie_cuda_span *extra[]={&a->moe.router,&a->moe.gate_up,&a->moe.down,&a->moe.logits,&a->moe.weights,&a->moe.act,&a->moe.pair_output,&a->moe.plan.picks,&a->moe.plan.members,&a->moe.plan.items,&a->moe.plan.counts,&a->moe.plan.rank,&a->moe.plan.hist,&a->input,&a->output,&a->output_pss,&a->status};
    for(unsigned i=0;i<17;++i) { p[n++]=extra[i]; }
    assert(n==96);
}
#endif
