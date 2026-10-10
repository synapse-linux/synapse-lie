/* SPDX-License-Identifier: MIT */
#include "cuda_guard.h"
#include "cuda_attn_internal.h"
#include "cuda_output_projection.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static lie_status validate(const lie_cuda_attn_block_args *a,const lie_cuda_span *guard,int storage,lie_error *e) {
    if (!a || a->abi_version!=LIE_CUDA_ATTN_BLOCK_ABI || a->struct_bytes!=sizeof(*a)) return bad(e,"Invalid attention block ABI");
    if(a->tile_rows) {
        uintptr_t control=(uintptr_t)a->tile_control.data;
        if(!control || control%4 || a->tile_control.bytes<8 || control>UINTPTR_MAX-8)
            return bad(e,"Invalid attention tile control span");
    }
    const lie_cuda_attn_prep_args *p=&a->prep;const lie_cuda_qsa_score_args *q=&a->index;const lie_cuda_qsa_select_args *s=&a->selection;
    const lie_cuda_attention_args *t=&a->attention;const lie_cuda_attn_gate_args *g=&a->gate;const lie_cuda_qmm_args *in=&a->input,*out=&a->output;
    lie_cuda_attn_prep_sizes ps;lie_status r=storage?lie_cuda_attn_prep_layout(p,&ps,e):lie_cuda_attn_prep_validate(p,&ps,e);if (r!=LIE_OK) return r;
    lie_cuda_qsa_score_sizes qs;r=storage?lie_cuda_qsa_score_layout(q,&qs,e):lie_cuda_qsa_score_validate(q,&qs,e);if (r!=LIE_OK) return r;
    lie_cuda_qsa_select_sizes ss;r=storage?lie_cuda_qsa_select_layout(s,&ss,e):lie_cuda_qsa_select_validate(s,&ss,e);if (r!=LIE_OK) return r;
    lie_cuda_attention_sizes ts;r=storage?lie_cuda_attention_layout(t,&ts,e):lie_cuda_attention_validate(t,&ts,e);if (r!=LIE_OK) return r;
    lie_cuda_attn_gate_sizes gs;r=lie_cuda_attn_gate_validate(g,&gs,e);if (r!=LIE_OK) return r;
    lie_cuda_qmm_sizes si,so;r=lie_cuda_qmm_validate(in,&si,e);if (r!=LIE_OK) return r;r=lie_cuda_output_validate(out,&so,e);if (r!=LIE_OK) return r;
    uint32_t tile=a->tile_rows?a->tile_rows:p->rows;
    if (!tile || tile>p->rows || (a->tile_rows && tile>256) ||
        (!a->tile_rows && (a->tile_control.data || a->tile_control.bytes)))
        return bad(e,"Invalid attention tile size/control");
    if (tile!=q->rows || tile!=s->rows || tile!=t->rows || p->rows!=g->rows || p->rows!=in->m || p->rows!=out->m ||
        p->capacity!=q->capacity || p->capacity!=s->capacity || p->capacity!=t->capacity || p->context!=q->context || p->context!=s->context || p->context!=t->context ||
        p->stream!=q->stream || p->stream!=s->stream || p->stream!=t->stream || p->stream!=g->stream || p->stream!=in->stream || p->stream!=out->stream ||
        p->epsilon!=q->epsilon || p->rope_mode!=q->rope_mode || p->section_h!=q->section_h || p->section_w!=q->section_w || p->bits!=t->bits ||
        q->budget!=2048 || s->budget!=2048 || s->ratio!=4 || in->mode!=out->mode || in->k>1048576 || in->n!=13952 || out->k!=6144 ||
        out->n!=in->k || out->input_stride!=6144 || in->output_f32)
        return bad(e,"Attention block geometry, mode or streams differ");
    if (in->output.data!=p->projected.data || out->x.data!=g->out.data || out->sums.data!=g->sums.data ||
        q->position.data!=(a->tile_rows?a->tile_control.data:p->position.data) || s->position.data!=q->position.data || t->position.data!=q->position.data ||
        q->keys.data!=p->index_keys.data || q->queries.data!=p->iq.data || q->inv_freq.data!=p->inv_freq.data || q->rope.data!=p->rope.data || q->delta.data!=p->delta.data ||
        s->scores.data!=q->scores.data || t->q.data!=p->q.data || t->k.data!=p->k.data || t->v.data!=p->v.data ||
        t->k_scales.data!=p->k_scales.data || t->v_scales.data!=p->v_scales.data || t->prep_status.data!=p->status.data ||
        t->ids.data!=s->ids.data || t->counts.data!=s->counts.data || t->sparse.data!=s->sparse.data || t->selection_status.data!=s->status.data ||
        g->input.data!=t->out.data || g->projected.data!=p->projected.data || g->upstream_status.data!=(a->tile_rows?(char*)a->tile_control.data+4:t->status.data))
        return bad(e,"Attention block stage connections differ");
    if(!storage) {
        r=lie_cuda_qsa_score_guard_validate(q,p->status,e);if (r!=LIE_OK) return r;
        r=lie_cuda_qsa_select_guard_validate(s,q->pool_status,q->row_status,e);if (r!=LIE_OK) return r;
    }
    r=lie_cuda_output_guard_validate(out,g->status,e);if (r!=LIE_OK) return r;
    uintptr_t flag=(uintptr_t)a->status.data;
    if (!flag || flag%4 || a->status.bytes<4 || flag>UINTPTR_MAX-4) return bad(e,"Invalid attention block status span");
    lie_cuda_span spans[46];uint64_t n[46];lie_cuda_attn_block_spans(a,spans,n);
    unsigned first=storage?32:0;
    for (unsigned i=first;i<46;++i) for (unsigned j=first;j<i;++j) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if (n[i] && n[j] && x<y+n[j] && y<x+n[i]) return bad(e,"Attention block canonical spans overlap");
    }
    return guard?lie_cuda_guard_spans(*guard,spans+first,n+first,46-first,e):LIE_OK;
}

/* Validated descriptors only; canonical order shared by block/layer checks. */
void lie_cuda_attn_block_spans(const lie_cuda_attn_block_args *a,lie_cuda_span out_spans[46],uint64_t out_bytes[46]) {
    const lie_cuda_attn_prep_args *p=&a->prep;const lie_cuda_qsa_score_args *q=&a->index;const lie_cuda_qsa_select_args *s=&a->selection;
    const lie_cuda_attention_args *t=&a->attention;const lie_cuda_attn_gate_args *g=&a->gate;const lie_cuda_qmm_args *in=&a->input,*out=&a->output;
    lie_cuda_attn_prep_sizes ps;lie_cuda_attn_prep_layout(p,&ps,NULL);lie_cuda_qsa_score_sizes qs;lie_cuda_qsa_score_layout(q,&qs,NULL);
    lie_cuda_qsa_select_sizes ss;lie_cuda_qsa_select_layout(s,&ss,NULL);lie_cuda_attention_sizes ts;lie_cuda_attention_layout(t,&ts,NULL);
    lie_cuda_attn_gate_sizes gs;lie_cuda_attn_gate_layout(g,&gs,NULL);lie_cuda_qmm_sizes si,so;lie_cuda_qmm_plan(in,&si,NULL);lie_cuda_output_plan(out,&so,NULL);
    const lie_cuda_span spans[]={p->position,p->projected,p->q_scale,p->k_scale,p->i_scale,p->inv_freq,p->rope,p->delta,p->q,p->k,p->v,p->k_scales,p->v_scales,p->iq,p->index_keys,p->status,
        q->pooled,q->scale,q->scores,q->pool_status,q->row_status,s->ids,s->counts,s->sparse,s->status,
        t->partial_o,t->partial_m,t->partial_l,t->out,t->plan_status,t->chunk_status,t->status,g->out,g->sums,g->status,
        in->x,in->words,in->scales,in->biases,in->sums,out->words,out->scales,out->biases,out->output,a->status,a->tile_control};
    const uint64_t n[]={ps.position,ps.projected,ps.q_scale,ps.k_scale,ps.i_scale,ps.inv_freq,ps.rope,ps.delta,ps.q,ps.k,ps.v,ps.k_scales,ps.v_scales,ps.iq,ps.index_keys,ps.status,
        qs.pooled,qs.scale,qs.scores,qs.pool_status,qs.row_status,ss.ids,ss.counts,ss.sparse,ss.status,
        ts.partial_o,ts.partial_m,ts.partial_l,gs.input,ts.plan_status,ts.chunk_status,ts.status,gs.out,gs.sums,gs.status,
        si.input_bytes,si.words_bytes,si.parameter_bytes,si.parameter_bytes,si.sums_bytes,so.words_bytes,so.parameter_bytes,so.parameter_bytes,so.output_bytes,4,a->tile_rows?8:0};
    _Static_assert(sizeof(spans)/sizeof(*spans)==46 && sizeof(n)/sizeof(*n)==46,"Canonical attention block span count");
    for (unsigned i=0;i<46;++i) { out_spans[i]=spans[i];out_bytes[i]=n[i]; }
}

lie_status lie_cuda_attn_block_validate(const lie_cuda_attn_block_args *a,lie_error *e) { return validate(a,NULL,0,e); }
lie_status lie_cuda_attn_block_guard_validate(const lie_cuda_attn_block_args *a,lie_cuda_span guard,lie_error *e) { return validate(a,&guard,0,e); }
lie_status lie_cuda_attn_block_storage_base_validate(const lie_cuda_attn_block_args *a,const lie_cuda_span *guard,lie_error *e) { return validate(a,guard,1,e); }
