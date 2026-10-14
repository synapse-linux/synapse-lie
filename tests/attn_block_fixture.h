/* SPDX-License-Identifier: MIT */
/* Shared fixture wiring; allocator may return fake addresses for CPU contracts. */
#ifndef LIE_TEST_ATTN_BLOCK_FIXTURE_H
#define LIE_TEST_ATTN_BLOCK_FIXTURE_H
#include "lie/cuda_attn_block.h"
#include <assert.h>
static lie_cuda_attn_block_args lie_test_attn_block_make(unsigned rows,unsigned cap,unsigned mode,unsigned bits,unsigned rope,void *stream,lie_cuda_span (*alloc)(size_t)) {
    lie_error e={0};lie_cuda_attn_block_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.prep=(lie_cuda_attn_prep_args){.abi_version=1,.struct_bytes=sizeof(a.prep),.rows=rows,.capacity=cap,.context=cap,.bits=bits,.rope_mode=rope,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=stream};
    lie_cuda_attn_prep_sizes p;assert(lie_cuda_attn_prep_layout(&a.prep,&p,&e)==LIE_OK);
#define P(name) a.prep.name=alloc(p.name)
    P(position);P(projected);P(q_scale);P(k_scale);P(i_scale);P(inv_freq);P(rope);P(delta);P(q);P(k);P(v);P(k_scales);P(v_scales);P(iq);P(index_keys);P(status);
#undef P
    a.index=(lie_cuda_qsa_score_args){.abi_version=1,.struct_bytes=sizeof(a.index),.rows=rows,.capacity=cap,.context=cap,.budget=2048,.rope_mode=rope,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=stream,
        .position=a.prep.position,.keys=a.prep.index_keys,.queries=a.prep.iq,.inv_freq=a.prep.inv_freq,.rope=a.prep.rope,.delta=a.prep.delta};
    lie_cuda_qsa_score_sizes q;assert(lie_cuda_qsa_score_layout(&a.index,&q,&e)==LIE_OK);
    a.index.pooled=alloc(q.pooled);a.index.scale=alloc(q.scale);a.index.scores=alloc(q.scores);a.index.pool_status=alloc(q.pool_status);a.index.row_status=alloc(q.row_status);
    a.selection=(lie_cuda_qsa_select_args){.abi_version=1,.struct_bytes=sizeof(a.selection),.rows=rows,.capacity=cap,.context=cap,.budget=2048,.ratio=4,.stream=stream,.position=a.prep.position,.scores=a.index.scores};
    lie_cuda_qsa_select_sizes s;assert(lie_cuda_qsa_select_layout(&a.selection,&s,&e)==LIE_OK);
    a.selection.ids=alloc(s.ids);a.selection.counts=alloc(s.counts);a.selection.sparse=alloc(s.sparse);a.selection.status=alloc(s.status);
    a.attention=(lie_cuda_attention_args){.abi_version=1,.struct_bytes=sizeof(a.attention),.rows=rows,.capacity=cap,.context=cap,.bits=bits,.stream=stream,
        .position=a.prep.position,.q=a.prep.q,.k=a.prep.k,.v=a.prep.v,.k_scales=a.prep.k_scales,.v_scales=a.prep.v_scales,.ids=a.selection.ids,.counts=a.selection.counts,.sparse=a.selection.sparse,.prep_status=a.prep.status,.selection_status=a.selection.status};
    lie_cuda_attention_sizes t;assert(lie_cuda_attention_layout(&a.attention,&t,&e)==LIE_OK);
    a.attention.partial_o=alloc(t.partial_o);a.attention.partial_m=alloc(t.partial_m);a.attention.partial_l=alloc(t.partial_l);a.attention.out=alloc(t.out);a.attention.plan_status=alloc(t.plan_status);a.attention.chunk_status=alloc(t.chunk_status);a.attention.status=alloc(t.status);
    a.gate=(lie_cuda_attn_gate_args){.abi_version=1,.struct_bytes=sizeof(a.gate),.rows=rows,.stream=stream,.input=a.attention.out,.projected=a.prep.projected,.upstream_status=a.attention.status};
    lie_cuda_attn_gate_sizes g;assert(lie_cuda_attn_gate_layout(&a.gate,&g,&e)==LIE_OK);
    a.gate.out=alloc(g.out);a.gate.sums=alloc(g.sums);a.gate.status=alloc(g.status);
    a.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(a.input),.m=rows,.n=13952,.k=2560,.input_stride=2568,.mode=mode,.stream=stream,.output=a.prep.projected};
    lie_cuda_qmm_sizes si;assert(lie_cuda_qmm_plan(&a.input,&si,&e)==LIE_OK);
    a.input.x=alloc(si.input_bytes);a.input.words=alloc(si.words_bytes);a.input.scales=alloc(si.parameter_bytes);a.input.biases=alloc(si.parameter_bytes);a.input.sums=alloc(si.sums_bytes);
    a.output=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(a.output),.m=rows,.n=2560,.k=6144,.input_stride=6144,.mode=mode,.stream=stream,.x=a.gate.out,.sums=a.gate.sums};
    lie_cuda_qmm_sizes so;assert(lie_cuda_qmm_plan(&a.output,&so,&e)==LIE_OK);
    a.output.words=alloc(so.words_bytes);a.output.scales=alloc(so.parameter_bytes);a.output.biases=alloc(so.parameter_bytes);a.output.output=alloc(so.output_bytes);a.status=alloc(4);return a;
}
static void lie_test_attn_block_spans(lie_cuda_attn_block_args *a,lie_cuda_span **p) {
    lie_cuda_span *all[]={&a->prep.position,&a->prep.projected,&a->prep.q_scale,&a->prep.k_scale,&a->prep.i_scale,&a->prep.inv_freq,&a->prep.rope,&a->prep.delta,&a->prep.q,&a->prep.k,&a->prep.v,&a->prep.k_scales,&a->prep.v_scales,&a->prep.iq,&a->prep.index_keys,&a->prep.status,
        &a->index.pooled,&a->index.scale,&a->index.scores,&a->index.pool_status,&a->index.row_status,&a->selection.ids,&a->selection.counts,&a->selection.sparse,&a->selection.status,
        &a->attention.partial_o,&a->attention.partial_m,&a->attention.partial_l,&a->attention.out,&a->attention.plan_status,&a->attention.chunk_status,&a->attention.status,
        &a->gate.out,&a->gate.sums,&a->gate.status,&a->input.x,&a->input.words,&a->input.scales,&a->input.biases,&a->input.sums,&a->output.words,&a->output.scales,&a->output.biases,&a->output.output,&a->status};
    for (unsigned i=0;i<45;++i) p[i]=all[i];
}
#endif
