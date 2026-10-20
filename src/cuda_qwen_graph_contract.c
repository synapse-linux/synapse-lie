/* SPDX-License-Identifier: MIT */
/* Model composition and arena planning; no numerical CPU forward. */
#include "cuda_qwen_graph_internal.h"
#include "cuda_deferred_internal.h"
#include "cuda_output_projection.h"
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
#define TRY(x) do { lie_status r_=(x);if(r_!=LIE_OK)return r_; } while(0)
lie_cuda_span lie_qwen_graph_reserve(lie_qwen_graph_arena *a,uint64_t n) {
    if(!n)return (lie_cuda_span){0};
    if(a->used>UINT64_MAX-15) { a->failed=1;return (lie_cuda_span){0}; }
    uint64_t at=(a->used+15)&~UINT64_C(15);
    if(at>a->capacity || n>a->capacity-at || n>SIZE_MAX) { a->failed=1;return (lie_cuda_span){0}; }
    a->used=at+n;return (lie_cuda_span){a->base?(char*)a->base+at:NULL,n};
}
static lie_cuda_span take(lie_qwen_graph_build *b,uint64_t n) { return lie_qwen_graph_reserve(&b->arena,n); }
static lie_cuda_span sub(lie_cuda_span p,uint64_t at,uint64_t n) {
    if(!n)return (lie_cuda_span){0};
    if(at>p.bytes || n>p.bytes-at || !p.data)return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)p.data+at,n};
}
static lie_status finish(lie_qwen_graph_build *b,lie_error *e) { return b->arena.failed?bad(e,"Qwen graph arena capacity exceeded"):LIE_OK; }
static lie_cuda_qmm_args projection(lie_qwen_graph_build *b,uint32_t n,uint32_t k,const lie_cuda_qwen_matrix *w,lie_cuda_span x,lie_cuda_span sums,lie_cuda_span out) {
    lie_cuda_qmm_args a={.abi_version=1,.struct_bytes=sizeof(a),.m=b->rows,.n=n,.k=k,.input_stride=k,.mode=b->mode,.stream=b->stream,.x=x,.sums=sums,.output=out,.kernel_setup=b->kernel_setup};
    if(w) { a.words=w->words;a.scales=w->scales;a.biases=w->biases; }return a;
}
static lie_status branch_projection(lie_qwen_graph_build *b,uint32_t k,const lie_cuda_qwen_matrix *w,
    lie_cuda_span x,lie_cuda_span sums,lie_cuda_qmm_args *out,lie_error *e) {
    *out=projection(b,b->c->hidden,k,w,x,sums,(lie_cuda_span){0});
    lie_cuda_qmm_sizes z;TRY(lie_cuda_qmm_plan(out,&z,e));
    if(b->original && !b->mode && z.split_k>1)out->output_f32=1;
    TRY(lie_cuda_output_plan(out,&z,e));out->output=take(b,z.output_bytes);
    /* Decode split-K QMM reduces ordinary BF16 projections through a
     * separate FP32 partial buffer. Original branch projections that expose
     * FP32 slices use the output itself as their retained slice storage. */
    if(!out->output_f32)out->partials=take(b,z.partials_bytes);
    return finish(b,e);
}
static lie_status hc(lie_qwen_graph_build *b,const lie_cuda_qwen_hc_weights *w,uint32_t inject,lie_cuda_hc_args *a,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;
    *a=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(*a),.rows=b->rows,.dims=c->hidden,.streams=c->hc_streams,.low=c->hc_lowrank,.has_inject=inject,.prefill=b->mode,.epsilon=(float)c->rms_epsilon,.stream=b->stream,.kernel_setup=b->kernel_setup};
    if(b->original && lie_cuda_hc_tiled_decode_eligible(a))a->weight_layout=LIE_HC_WEIGHT_TILED;
    lie_cuda_hc_sizes z;TRY(lie_cuda_hc_layout(a,&z,e));
    for(unsigned i=0;i<LIE_HC_DOWN_WORDS;++i)if(i!=LIE_HC_SCALE)a->buffers[i]=take(b,z.bytes[i]);
    if(w) {
        const lie_cuda_qwen_matrix *down=a->weight_layout==LIE_HC_WEIGHT_TILED?&w->down_tiled:&w->down;
        const lie_cuda_qwen_matrix *up=a->weight_layout==LIE_HC_WEIGHT_TILED?&w->up_tiled:&w->up;
        a->buffers[LIE_HC_SCALE]=w->scale;
        a->buffers[LIE_HC_DOWN_WORDS]=down->words;a->buffers[LIE_HC_DOWN_SCALES]=down->scales;a->buffers[LIE_HC_DOWN_BIASES]=down->biases;
        a->buffers[LIE_HC_UP_WORDS]=up->words;a->buffers[LIE_HC_UP_SCALES]=up->scales;a->buffers[LIE_HC_UP_BIASES]=up->biases;
    }
    return finish(b,e);
}
/* Keep the pre-existing admitted offsets while actually sharing mutable HC
 * loans. Reserved slack is not a claimed memory saving. Separate injection
 * regions survive the first HC until the preceding MoE has been consumed. */
static void shared_hc(lie_qwen_graph_build *b,lie_cuda_hc_args *h,lie_cuda_hc_args *m) {
    if(!b->deferred)return;
    h->buffers[LIE_HC_H]=b->input;h->buffers[LIE_HC_PSS]=b->pss;
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i))m->buffers[i]=h->buffers[i];
}
static lie_status moe(lie_qwen_graph_build *b,const lie_cuda_qwen_layer_weights *w,lie_cuda_span input,lie_cuda_moe_args *a,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;
    /* Complete v0.6.1 multi-dispatch uses grouped BF16 experts for base-model
     * rounds as well as prompt passes. HC/GDN/QMM retain their own mode. */
    *a=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(*a),.dims=c->hidden,.width=c->moe_width,.input_stride=c->hidden,.x=input,.launch=b->expert_launch,.kernel_setup=b->kernel_setup,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=b->rows,.slots=c->top_k+1,.experts=c->experts+1,.prefill=1,.stream=b->stream}};
    lie_cuda_moe_sizes z;TRY(lie_cuda_moe_pairs_layout(a,&z,e));
    if(w) { a->router=w->router;a->gate_up=w->gate_up;a->down=w->down; }
#define M(name) a->name=take(b,z.name)
    M(logits);M(weights);M(act);M(pair_output);
#undef M
#define P(name) a->plan.name=take(b,z.plan.name##_bytes)
    P(picks);P(members);P(items);P(counts);P(rank);P(hist);
#undef P
    return finish(b,e);
}
lie_status lie_qwen_graph_linear(lie_qwen_graph_build *b,uint32_t layer,const lie_cuda_qwen_layer_weights *w,lie_cuda_linear_layer_args *a,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(b->host,layer);
    if(!h || !h->gdn)return bad(e,"Missing linear graph binding");
    *a=(lie_cuda_linear_layer_args){.abi_version=1,.struct_bytes=sizeof(*a),.input=b->input,.output=b->output,.output_pss=b->pss,.status=b->status};
    TRY(hc(b,w?&w->hc[0]:NULL,1,&a->attention_hc,e));TRY(hc(b,w?&w->hc[1]:NULL,1,&a->mlp_hc,e));
    shared_hc(b,&a->attention_hc,&a->mlp_hc);
    a->gdn=(lie_cuda_gdn_block_args){.abi_version=1,.struct_bytes=sizeof(a->gdn),
        .gdn={.abi_version=1,.struct_bytes=sizeof(lie_cuda_gdn_args),.mode=b->mode,.rows=b->rows,.nk=c->key_heads,.nv=c->value_heads,.epsilon=(float)c->rms_epsilon,.launch=b->gdn_launch,.stream=b->stream}};
    lie_cuda_gdn_sizes z;TRY(lie_cuda_gdn_layout(&a->gdn.gdn,&z,e));lie_cuda_span *p=a->gdn.gdn.buffers;
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)if(i!=LIE_GDN_CONV_IN && i!=LIE_GDN_STATE_IN && i!=LIE_GDN_STATE_OUT && i!=LIE_GDN_CONV_OUT &&
        i!=LIE_GDN_CONV_WEIGHT && i!=LIE_GDN_A_LOG && i!=LIE_GDN_DT_BIAS && i!=LIE_GDN_NORM)p[i]=take(b,z.bytes[i]);
    if(b->state.layers) {
        const lie_cuda_qwen_layer_state *s=&b->state.layers[layer];unsigned cur=b->state.current;
        p[LIE_GDN_CONV_IN]=s->convolution[cur];p[LIE_GDN_CONV_OUT]=s->convolution[1-cur];p[LIE_GDN_STATE_IN]=s->recurrent[cur];p[LIE_GDN_STATE_OUT]=s->recurrent[1-cur];
    }
    if(w) {
        unsigned ids[]={LIE_GDN_CONV_WEIGHT,LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM};
        uint64_t offsets[]={h->gdn_layout.conv_offset,h->gdn_layout.a_log_offset,h->gdn_layout.dt_bias_offset,h->gdn_layout.norm_offset};
        for(unsigned i=0;i<4;++i)p[ids[i]]=lie_cuda_qwen_branch_parameter(&w->branch,i,offsets[i],z.bytes[ids[i]]);
    }
    a->gdn.input=projection(b,z.projection_width,c->hidden,w?&w->branch.input:NULL,a->attention_hc.buffers[LIE_HC_MIXED],a->attention_hc.buffers[LIE_HC_MIX_SUMS],p[LIE_GDN_PROJECTION]);
    TRY(branch_projection(b,c->value_heads*128,w?&w->branch.output:NULL,p[LIE_GDN_OUTPUT],p[LIE_GDN_SUMS],&a->gdn.output,e));
    TRY(moe(b,w,a->mlp_hc.buffers[LIE_HC_MIXED],&a->moe,e));return finish(b,e);
}
lie_status lie_qwen_graph_linear_cycle(lie_qwen_graph_build *b,uint32_t layer,const lie_cuda_qwen_layer_weights *w,
    const lie_cuda_gdn_round_args *round,lie_cuda_linear_cycle_args *a,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(b->host,layer);
    if(!h || !h->gdn || !w || !round || b->mode || !b->deferred)return bad(e,"Missing original linear-cycle graph binding");
    *a=(lie_cuda_linear_cycle_args){.abi_version=1,.struct_bytes=sizeof(*a),.round=*round,.input=b->input,.output=b->output,.output_pss=b->pss,.status=b->status};
    TRY(hc(b,&w->hc[0],1,&a->attention_hc,e));TRY(hc(b,&w->hc[1],1,&a->mlp_hc,e));
    shared_hc(b,&a->attention_hc,&a->mlp_hc);
    uint32_t pw=(2u*c->key_heads+2u*c->value_heads)*128u+2u*c->value_heads;
    a->projection=projection(b,pw,c->hidden,&w->branch.input,a->attention_hc.buffers[LIE_HC_MIXED],a->attention_hc.buffers[LIE_HC_MIX_SUMS],round->front.buffers[LIE_GDN_IO_P]);
    TRY(branch_projection(b,c->value_heads*128u,&w->branch.output,round->back.buffers[LIE_GDN_IO_OUT],round->back.buffers[LIE_GDN_IO_XS],&a->output_projection,e));
    TRY(moe(b,w,a->mlp_hc.buffers[LIE_HC_MIXED],&a->moe,e));return finish(b,e);
}
static lie_status attention(lie_qwen_graph_build *b,uint32_t layer,const lie_cuda_qwen_layer_weights *w,lie_cuda_span input,lie_cuda_span sums,lie_cuda_attn_block_args *a,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(b->host,layer);
    if(!h || !h->attention)return bad(e,"Missing attention graph binding");
    *a=(lie_cuda_attn_block_args){.abi_version=1,.struct_bytes=sizeof(*a)};
    a->prep=(lie_cuda_attn_prep_args){.abi_version=1,.struct_bytes=sizeof(a->prep),.rows=b->rows,.capacity=b->capacity,.context=b->context,.bits=b->bits,.epsilon=(float)c->rms_epsilon,.stream=b->stream,.position=b->state.position};
    lie_cuda_attn_prep_sizes p;TRY(lie_cuda_attn_prep_layout(&a->prep,&p,e));
#define P(name) a->prep.name=take(b,p.name)
    P(projected);P(q);P(iq);P(status);
#undef P
    if(b->state.layers) {
        const lie_cuda_qwen_layer_state *s=&b->state.layers[layer];a->prep.k=s->k;a->prep.v=s->v;a->prep.k_scales=s->k_scales;a->prep.v_scales=s->v_scales;a->prep.index_keys=s->index_keys;
    }
    if(w) {
        const lie_qwen_attn_weight_layout *l=&h->attention_layout;
        a->prep.q_scale=lie_cuda_qwen_branch_parameter(&w->branch,0,l->q_offset,p.q_scale);a->prep.k_scale=lie_cuda_qwen_branch_parameter(&w->branch,1,l->k_offset,p.k_scale);
        a->prep.i_scale=lie_cuda_qwen_branch_parameter(&w->branch,2,l->iq_offset,p.i_scale);a->prep.inv_freq=lie_cuda_qwen_branch_parameter(&w->branch,4,l->inv_offset,p.inv_freq);
    }
    /* Original prompt windows reuse 256 rows. Original multi decode instead
     * keeps one full-cohort Scratch(R), including all row/sparse views. */
    uint32_t tile=b->multi?b->rows:b->rows>256?256:b->rows;
    int prefill_storage=b->original && b->mode;
    int compact_storage=prefill_storage || b->multi==2;
    lie_cuda_span position=a->prep.position;
    if(tile<b->rows || prefill_storage) { a->tile_rows=tile;a->tile_control=take(b,8);position=(lie_cuda_span){a->tile_control.data,4}; }
    a->index=(lie_cuda_qsa_score_args){.abi_version=1,.struct_bytes=sizeof(a->index),.rows=tile,.capacity=b->capacity,.context=b->context,.budget=c->index_budget,.epsilon=(float)c->rms_epsilon,.stream=b->stream,
        .position=position,.keys=a->prep.index_keys,.queries=a->prep.iq,.inv_freq=a->prep.inv_freq};
    lie_cuda_qsa_score_sizes q;TRY(lie_cuda_qsa_score_layout(&a->index,&q,e));
    if(b->state.layers)a->index.pooled=b->state.layers[layer].pooled;
    if(w)a->index.scale=lie_cuda_qwen_branch_parameter(&w->branch,3,h->attention_layout.ik_offset,q.scale);
    a->index.scores=take(b,compact_storage && b->capacity<=2048?0:q.scores);a->index.pool_status=take(b,q.pool_status);a->index.row_status=take(b,q.row_status);
    a->selection=(lie_cuda_qsa_select_args){.abi_version=1,.struct_bytes=sizeof(a->selection),.rows=tile,.capacity=b->capacity,.context=b->context,.budget=c->index_budget,.ratio=c->index_ratio,.stream=b->stream,.position=position,.scores=a->index.scores};
    lie_cuda_qsa_select_sizes ss;TRY(lie_cuda_qsa_select_layout(&a->selection,&ss,e));
#define S(name) a->selection.name=take(b,ss.name)
    S(ids);S(counts);S(sparse);S(status);
#undef S
    a->attention=(lie_cuda_attention_args){.abi_version=1,.struct_bytes=sizeof(a->attention),.rows=tile,.capacity=b->capacity,.context=b->context,.bits=b->bits,.stream=b->stream,
        .position=position,.q=a->prep.q,.k=a->prep.k,.v=a->prep.v,.k_scales=a->prep.k_scales,.v_scales=a->prep.v_scales,.ids=a->selection.ids,.counts=a->selection.counts,.sparse=a->selection.sparse,.prep_status=a->prep.status,.selection_status=a->selection.status};
    lie_cuda_attention_sizes t;
    TRY(compact_storage?lie_cuda_attention_storage_layout(&a->attention,b->capacity,&t,e):lie_cuda_attention_layout(&a->attention,&t,e));
#define A(name) a->attention.name=take(b,t.name)
    A(partial_o);A(partial_m);A(partial_l);A(plan_status);A(chunk_status);A(status);
    a->attention.out=take(b,(uint64_t)b->rows*6144*2);
#undef A
    a->gate=(lie_cuda_attn_gate_args){.abi_version=1,.struct_bytes=sizeof(a->gate),.rows=b->rows,.stream=b->stream,.input=a->attention.out,.projected=a->prep.projected,.upstream_status=a->tile_rows?(lie_cuda_span){a->tile_control.data?(char*)a->tile_control.data+4:NULL,4}:a->attention.status};
    lie_cuda_attn_gate_sizes g;TRY(lie_cuda_attn_gate_layout(&a->gate,&g,e));a->gate.out=take(b,g.out);a->gate.sums=take(b,g.sums);a->gate.status=take(b,g.status);
    a->input=projection(b,13952,c->hidden,w?&w->branch.input:NULL,input,sums,a->prep.projected);
    TRY(branch_projection(b,6144,w?&w->branch.output:NULL,a->gate.out,a->gate.sums,&a->output,e));
    a->status=take(b,4);return finish(b,e);
}
lie_status lie_qwen_graph_attention(lie_qwen_graph_build *b,uint32_t layer,const lie_cuda_qwen_layer_weights *w,lie_cuda_attn_layer_args *a,lie_error *e) {
    *a=(lie_cuda_attn_layer_args){.abi_version=1,.struct_bytes=sizeof(*a),.input=b->input,.output=b->output,.output_pss=b->pss,.status=b->status};
    TRY(hc(b,w?&w->hc[0]:NULL,1,&a->attention_hc,e));TRY(hc(b,w?&w->hc[1]:NULL,1,&a->mlp_hc,e));
    shared_hc(b,&a->attention_hc,&a->mlp_hc);
    TRY(attention(b,layer,w,a->attention_hc.buffers[LIE_HC_MIXED],a->attention_hc.buffers[LIE_HC_MIX_SUMS],&a->attention,e));
    return moe(b,w,a->mlp_hc.buffers[LIE_HC_MIXED],&a->moe,e);
}
lie_status lie_qwen_graph_ple(lie_qwen_graph_build *b,uint32_t ordinal,const lie_cuda_qwen_ple_weights *w,lie_cuda_ple_args *a,lie_cuda_span *raw,lie_affine4_layout *raw_layout,lie_error *e) {
    const lie_qwen_mlx_config *c=b->c;const lie_qwen_ple_weights *host=lie_qwen_model_weights_ple(b->host,ordinal);
    lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(host),&ni,e));
    size_t scratch;TRY(lie_qwen_ple_weights_gather_layout(host,b->rows*ni.heads,raw_layout,&scratch,e));
    *raw=take(b,raw_layout->bytes);
    *a=(lie_cuda_ple_args){.abi_version=LIE_CUDA_PLE_ABI,.struct_bytes=sizeof(*a),.rows=b->rows,.dims=c->hidden,.streams=c->hc_streams,.heads=ni.heads,.head_dim=ni.head_dim,
        .taps=c->ple_kernel,.dilation=c->ngram_size,.mode=b->mode,.table_bits=lie_qwen_ple_weights_table_bits(host),.epsilon=(float)c->rms_epsilon,.embedding_scale=w?w->embedding_scale:1.f,.stream=b->stream};
    lie_cuda_ple_sizes z;TRY(lie_cuda_ple_layout(a,&z,e));lie_cuda_span *p=a->buffers;
    p[LIE_PLE_WORDS]=sub(*raw,0,z.bytes[LIE_PLE_WORDS]);
    if(a->table_bits!=16) {p[LIE_PLE_SCALES]=sub(*raw,raw_layout->scales_offset,z.bytes[LIE_PLE_SCALES]);p[LIE_PLE_BIASES]=sub(*raw,raw_layout->biases_offset,z.bytes[LIE_PLE_BIASES]);}
    const unsigned work[]={LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,LIE_PLE_VALUES,LIE_PLE_GATED,LIE_PLE_PSS,LIE_PLE_NROW,LIE_PLE_EMBED_STATUS,LIE_PLE_GATE_STATUS};
    for(unsigned i=0;i<sizeof(work)/sizeof(*work);++i)p[work[i]]=take(b,z.bytes[work[i]]);
    p[LIE_PLE_H]=b->input;p[LIE_PLE_OUT]=b->output;p[LIE_PLE_UPSTREAM_STATUS]=b->upstream;p[LIE_PLE_STATUS]=b->status;
    if(b->state.ple)p[LIE_PLE_TAIL]=b->state.ple[ordinal].tail[b->state.current];
    if(w) {
        lie_qwen_ple_weight_layout l;TRY(lie_qwen_ple_weights_layout(host,&l,e));
        p[LIE_PLE_NK]=lie_cuda_qwen_ple_parameter(w,0,0,z.bytes[LIE_PLE_NK]);p[LIE_PLE_NQ]=lie_cuda_qwen_ple_parameter(w,1,l.query_norm_offset,z.bytes[LIE_PLE_NQ]);
        p[LIE_PLE_NC]=lie_cuda_qwen_ple_parameter(w,2,l.conv_norm_offset,z.bytes[LIE_PLE_NC]);p[LIE_PLE_CW]=lie_cuda_qwen_ple_parameter(w,3,l.conv_offset,z.bytes[LIE_PLE_CW]);
    }
    a->key=projection(b,c->hidden*c->hc_streams,ni.heads*ni.head_dim,w?&w->key:NULL,p[LIE_PLE_X],p[LIE_PLE_XS],p[LIE_PLE_KEYS]);
    a->value=projection(b,c->hidden,ni.heads*ni.head_dim,w?&w->value:NULL,p[LIE_PLE_X],p[LIE_PLE_XS],p[LIE_PLE_VALUES]);return finish(b,e);
}
lie_status lie_qwen_graph_head(lie_qwen_graph_build *b,const lie_cuda_qwen_global_weights *w,lie_cuda_head_args *a,lie_error *e) {
    *a=(lie_cuda_head_args){.abi_version=1,.struct_bytes=sizeof(*a),.upstream_status=b->upstream,.status=b->status};
    TRY(hc(b,w?&w->mixer:NULL,0,&a->mixer,e));
    /* The generic HC builder reserves H/PSS too. Those unused bytes are kept
     * in the admitted workspace so planning and binding remain identical. */
    a->mixer.buffers[LIE_HC_H]=b->input;a->mixer.buffers[LIE_HC_PSS]=b->pss;
    a->projection=projection(b,b->c->vocab,b->c->hidden,w?&w->head:NULL,a->mixer.buffers[LIE_HC_MIXED],a->mixer.buffers[LIE_HC_MIX_SUMS],b->logits);return finish(b,e);
}
static lie_status plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph_sizes *out,uint32_t multi,uint32_t reserve,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || !o || !out || c->vocab>1048576 || o->logits_rows>o->max_rows)return bad(e,"Invalid Qwen graph plan request");
    uint32_t head_rows=o->logits_rows?o->logits_rows:o->max_rows;
    lie_cuda_qwen_state_options so={o->capacity,o->max_rows,o->kv_bits,0,0,0};lie_cuda_qwen_state_sizes sz;
    TRY(lie_cuda_qwen_state_plan_reserved(c,&so,reserve,&sz,e));lie_cuda_qwen_graph_sizes z={0};
    lie_cache_extent extent;TRY(lie_cache_extent_plan(o->capacity,reserve,0,4,&extent,e));
    /* Both selected original and legacy entries borrow this arena. Keep the
     * maximum plan across their different prefill scratch layouts. */
    for(unsigned original=0;original<2;++original)for(unsigned mode=0;mode<2;++mode) {
        /* Account the original decode slices too. The legacy linear layout
         * conservatively includes scratch borrowed from cycle state at run
         * time, so both constructors fit this preallocated graph arena. */
        lie_qwen_graph_build b={.host=host,.c=c,.rows=o->max_rows,.mode=mode,.capacity=extent.physical_positions,.context=o->capacity,.bits=o->kv_bits,.original=original,.multi=mode?0:multi,.arena={.capacity=SIZE_MAX}};
        for(unsigned i=0;i<c->layers;++i) {
            b.arena.used=0;
            if(c->layer_types[i]==LIE_QWEN_LINEAR) { lie_cuda_linear_layer_args a;TRY(lie_qwen_graph_linear(&b,i,NULL,&a,e)); }
            else { lie_cuda_attn_layer_args a;TRY(lie_qwen_graph_attention(&b,i,NULL,&a,e)); }
            if(b.arena.used>z.working_bytes)z.working_bytes=b.arena.used;
        }
        for(unsigned i=0;i<c->ple_count;++i) {
            b.arena.used=0;lie_cuda_ple_args a;lie_cuda_span raw;lie_affine4_layout layout;TRY(lie_qwen_graph_ple(&b,i,NULL,&a,&raw,&layout,e));
            if(b.arena.used>z.working_bytes)z.working_bytes=b.arena.used;
        }
        b.rows=head_rows;b.arena.used=0;lie_cuda_head_args a;TRY(lie_qwen_graph_head(&b,NULL,&a,e));if(b.arena.used>z.working_bytes)z.working_bytes=b.arena.used;
    }
    if(o->max_rows>16) {
        uint64_t preparation=lie_cuda_hc_write_norm_scratch_bytes();
        if(preparation>z.working_bytes)z.working_bytes=preparation;
    }
    if(o->max_rows>=512 && c->hidden==2560 && c->hc_streams==4 && c->hc_lowrank==320) {
        uint64_t preparation=lie_cuda_hc_upmix_scratch_bytes();
        if(preparation>z.working_bytes)z.working_bytes=preparation;
    }
    lie_qwen_graph_arena p={.capacity=SIZE_MAX};uint64_t h=(uint64_t)o->max_rows*c->hidden*c->hc_streams*2,pss=(uint64_t)o->max_rows*(c->hidden/256)*c->hc_streams*4;
    lie_qwen_graph_reserve(&p,h);lie_qwen_graph_reserve(&p,h);lie_qwen_graph_reserve(&p,pss);lie_qwen_graph_reserve(&p,4);lie_qwen_graph_reserve(&p,4);
    z.residual_bytes=p.used;z.logits_bytes=(uint64_t)head_rows*c->vocab*2;lie_qwen_graph_reserve(&p,z.logits_bytes);lie_qwen_graph_reserve(&p,z.working_bytes);
    if(multi) {
        lie_qwen_graph_table_sizes tables;TRY(multi==2?lie_qwen_graph_tables_storage_plan(c,o,&tables,e):lie_qwen_graph_tables_plan(c,o,&tables,e));
        lie_qwen_graph_reserve(&p,tables.ints_bytes);lie_qwen_graph_reserve(&p,tables.pointers_bytes);
    }
    if(p.failed)return bad(e,"Qwen graph size overflow");
    z.device_bytes=p.used;*out=z;return LIE_OK;
}
lie_status lie_cuda_qwen_graph_plan(const lie_qwen_model_weights *h,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph_sizes *out,lie_error *e) {
    return plan(h,o,out,0,0,e);
}
lie_status lie_cuda_qwen_graph_multi_plan_reserved(const lie_qwen_model_weights *h,const lie_cuda_qwen_graph_options *o,uint32_t reserve,lie_cuda_qwen_graph_multi_sizes *out,lie_error *e) {
    if(!out)return bad(e,"Missing original multi Qwen graph size output");
    lie_cuda_qwen_graph_multi_sizes z;TRY(plan(h,o,&z.graph,1,reserve,e));
    lie_qwen_graph_table_sizes tables;TRY(lie_qwen_graph_tables_plan(lie_qwen_model_weights_config(h),o,&tables,e));
    z.pinned_bytes=tables.pinned_bytes;*out=z;return LIE_OK;
}
lie_status lie_cuda_qwen_graph_multi_plan(const lie_qwen_model_weights *h,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph_multi_sizes *out,lie_error *e) {
    return lie_cuda_qwen_graph_multi_plan_reserved(h,o,0,out,e);
}
lie_status lie_cuda_qwen_graph_multi_storage_plan_reserved(const lie_qwen_model_weights *h,const lie_cuda_qwen_graph_options *o,uint32_t reserve,lie_cuda_qwen_graph_multi_sizes *out,lie_error *e) {
    if(!out)return bad(e,"Missing dynamic multi Qwen graph size output");
    lie_cuda_qwen_graph_multi_sizes z;TRY(plan(h,o,&z.graph,2,reserve,e));
    lie_qwen_graph_table_sizes tables;TRY(lie_qwen_graph_tables_storage_plan(lie_qwen_model_weights_config(h),o,&tables,e));
    z.pinned_bytes=tables.pinned_bytes;*out=z;return LIE_OK;
}
