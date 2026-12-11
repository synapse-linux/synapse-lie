/* SPDX-License-Identifier: MIT */
/* Qwen4Exp QSA over original separate or jointly loaded GGUF Q8 projections. */
#include "lie/cuda_qwen4exp_attention.h"
#include "cuda_qwen4exp_attention_internal.h"
#include "cuda_attn_internal.h"
#include "cuda_attn_multi_internal.h"
#include "cuda_qsa_prefill_variants.h"
#include "lie/gguf.h"
#if LIE_SPARK_QSA_REFINE_PREFILL
#include "cuda_qsa_refine_arena.h"
#endif
#include <stdint.h>
#include <stdio.h>

enum { HIDDEN=2560,Q_WIDTH=12288,KV_WIDTH=512,IQ_WIDTH=512,IK_WIDTH=128,
       PROJECTED_WIDTH=13952,ATTN_WIDTH=6144 };

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static int q8(const lie_cuda_qwen4exp_tensor_view *v,uint64_t k,uint64_t n) {
    return v&&v->rank==2&&v->type==LIE_GGUF_Q8_0&&v->dimensions[0]==k&&
           v->dimensions[1]==n&&v->encoded.data;
}
static int span_valid(lie_cuda_span s,uint64_t bytes) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%4==0&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static lie_cuda_span window(lie_cuda_span s,uint64_t offset,uint64_t bytes) {
    if(!s.data||offset>s.bytes||bytes>s.bytes-offset)return (lie_cuda_span){0};
    return (lie_cuda_span){(uint8_t*)s.data+offset,bytes};
}
static void tile_qsa_args(const lie_cuda_qwen4exp_attention_args *a,
    uint32_t at,uint32_t rows,lie_cuda_qsa_score_args *q,lie_cuda_qsa_select_args *sel) {
    *q=a->index;
    q->rows=rows;
    q->context=a->prep.context-a->rows+at+rows;
    q->position=(lie_cuda_span){a->tile_control.data,4};
    q->queries=window(a->prep.iq,(uint64_t)at*1024u,(uint64_t)rows*1024u);
    *sel=a->selection;
    sel->rows=rows;
    sel->context=q->context;
    sel->position=q->position;
}
#if LIE_SPARK_QSA_REFINE_PREFILL
static int refine_tiles(const lie_cuda_qwen4exp_attention_args *a) {
    /* The last full tile determines whether this window needs the tail
     * reservation. A short final tile keeps generic selection. */
    return (a->qsa_prefill_variants&LIE_CUDA_QWEN4EXP_QSA_REFINE)&&
        a->tile_rows==256u&&lie_cuda_qsa_refine_prefill_regime(a->mode,
        a->tile_rows,a->index.context-a->rows%256u,a->index.capacity);
}
#endif
/* Original collective-forward projection: exact raw Q8 column concatenation.
 * Encoded children keep their GGUF extents; no dequantization or duplication. */
static lie_status joint_projection(const lie_cuda_qwen4exp_attention_args *a,
    lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->q,&a->k,&a->v,&a->index_q,&a->index_k};
    const uint32_t columns[]={Q_WIDTH,KV_WIDTH,KV_WIDTH,IQ_WIDTH,IK_WIDTH};
    uintptr_t base=(uintptr_t)a->q.encoded.data;uint64_t bytes=0;
    for(unsigned i=0;i<5;++i) {
        uint64_t n=(uint64_t)columns[i]*(HIDDEN/32u)*34u;
        uintptr_t address=(uintptr_t)weights[i]->encoded.data;
        if(!q8(weights[i],HIDDEN,columns[i]) || address%2u ||
           weights[i]->encoded.bytes!=n || bytes>UINTPTR_MAX-base ||
           address!=base+bytes || n>UINTPTR_MAX-base-bytes)
            return invalid(e,"Joint QSA projection requires exact adjacent original Q8 views");
        bytes+=n;
    }
    *out=a->q;out->dimensions[1]=PROJECTED_WIDTH;out->encoded.bytes=bytes;
    out->packed_q8_codes=(lie_cuda_span){0};
    out->packed_q8_scales=(lie_cuda_span){0};
    if(a->q.packed_joint_q8_columns) {
        if(a->q.packed_joint_q8_columns!=PROJECTED_WIDTH||
           !a->q.packed_joint_q8_codes.data||
           !a->q.packed_joint_q8_scales.data)
            return invalid(e,"Joint QSA packed Q8 prefix differs from its original views");
        out->packed_q8_codes=a->q.packed_joint_q8_codes;
        out->packed_q8_scales=a->q.packed_joint_q8_scales;
    }
    out->packed_joint_q8_codes=out->packed_joint_q8_scales=(lie_cuda_span){0};
    out->packed_joint_q8_columns=0u;
    return LIE_OK;
}
static lie_status projection_validate(const lie_cuda_qwen4exp_attention_args *a,
    lie_error *e) {
    if(a->projection_fused>1u)return invalid(e,"Invalid Qwen4Exp QSA projection selection");
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->q,&a->k,&a->v,&a->index_q,&a->index_k};
    const lie_cuda_span outputs[]={a->q_projection,a->k_projection,a->v_projection,
        a->index_q_projection,a->index_k_projection};
    for(unsigned j=0;j<5;++j) {
        lie_status s=a->upstream_status.data?
            lie_cuda_qwen4exp_dense_mm_guarded_validate(weights[j],a->rows,
                a->input_stride,a->x,outputs[j],0,a->stream,a->upstream_status,e):
            lie_cuda_qwen4exp_dense_mm_validate(weights[j],a->rows,a->input_stride,
                a->x,outputs[j],0,a->stream,e);
        if(s!=LIE_OK)return s;
    }
    if(a->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint;
        lie_status s=joint_projection(a,&joint,e);if(s!=LIE_OK)return s;
        return a->upstream_status.data?
            lie_cuda_qwen4exp_dense_mm_guarded_validate(&joint,a->rows,
                a->input_stride,a->x,a->prep.projected,0,a->stream,a->upstream_status,e):
            lie_cuda_qwen4exp_dense_mm_validate(&joint,a->rows,a->input_stride,
                a->x,a->prep.projected,0,a->stream,e);
    }
    return LIE_OK;
}
/* Multi-request decode must validate the same reusable split-K workspace and
 * explicit phase that enqueue consumes. The serial compatibility path above
 * retains its historical standalone validation contract. */
static lie_status projection_validate_multi(const lie_cuda_qwen4exp_attention_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_tensor_view joint;
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->q,&a->k,&a->v,&a->index_q,&a->index_k};
    lie_cuda_span outputs[]={a->q_projection,a->k_projection,a->v_projection,
        a->index_q_projection,a->index_k_projection};
    uint32_t count=5u;
    if(a->projection_fused) {
        lie_status s=joint_projection(a,&joint,e);if(s!=LIE_OK)return s;
        weights[0]=&joint;outputs[0]=a->prep.projected;count=1u;
    }
    for(uint32_t j=0;j<count;++j) {
        lie_status s=a->upstream_status.data?
            lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(weights[j],
                a->rows,a->input_stride,a->x,outputs[j],0,a->stream,
                a->upstream_status,a->q8_partials,a->mode,e):
            lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(weights[j],
                a->rows,a->input_stride,a->x,outputs[j],0,a->stream,
                a->q8_partials,a->mode,e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
static lie_status projection_enqueue(const lie_cuda_qwen4exp_attention_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_tensor_view joint;
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->q,&a->k,&a->v,&a->index_q,&a->index_k};
    lie_cuda_span outputs[]={a->q_projection,a->k_projection,a->v_projection,
        a->index_q_projection,a->index_k_projection};
    uint32_t count=5u;
    if(a->projection_fused) {
        lie_status s=joint_projection(a,&joint,e);if(s!=LIE_OK)return s;
        weights[0]=&joint;outputs[0]=a->prep.projected;count=1u;
    }
    for(uint32_t j=0;j<count;++j) {
        lie_status s=a->upstream_status.data?
            lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(weights[j],
                a->rows,a->input_stride,a->x,outputs[j],0,a->stream,
                a->upstream_status,a->q8_partials,a->mode,e):
            lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(weights[j],a->rows,
                a->input_stride,a->x,outputs[j],0,a->stream,a->q8_partials,a->mode,e);
        if(s!=LIE_OK)return s;
    }
    return a->projection_fused?LIE_OK:lie_cuda_qwen4exp_attention_pack_enqueue(
        a->rows,a->q_projection,a->k_projection,a->v_projection,
        a->index_q_projection,a->index_k_projection,a->prep.projected,
        a->upstream_status,a->stream,e);
}
static lie_status check_connections(const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_qwen4exp_attention_sizes *z,lie_error *e) {
    const lie_cuda_attn_prep_args *p=&a->prep;
    const lie_cuda_qsa_score_args *i=&a->index;
    const lie_cuda_qsa_select_args *s=&a->selection;
    const lie_cuda_attention_args *t=&a->attention;
    const lie_cuda_attn_gate_args *g=&a->gate;
    const uint32_t work_rows=a->tile_rows?a->tile_rows:a->rows;
    lie_cuda_span position=a->tile_rows?a->tile_control:p->position;
    lie_cuda_span gate_guard=a->tile_rows?
        (lie_cuda_span){(uint8_t*)a->tile_control.data+4,4}:t->status;
    if(p->rows!=a->rows||p->stream!=a->stream||p->projected.data==NULL||
       p->projected.bytes<z->projected_bytes||
       i->rows!=work_rows||s->rows!=work_rows||t->rows!=work_rows||g->rows!=a->rows||
       p->capacity!=i->capacity||p->capacity!=s->capacity||p->capacity!=t->capacity||
       p->context!=i->context||p->context!=s->context||p->context!=t->context||
       p->bits!=t->bits||p->stream!=i->stream||p->stream!=s->stream||
       p->stream!=t->stream||p->stream!=g->stream||
       i->budget!=2048||s->budget!=2048||s->ratio!=4||
       p->epsilon!=i->epsilon||p->rope_mode!=i->rope_mode||
       p->section_h!=i->section_h||p->section_w!=i->section_w||
       i->position.data!=position.data||s->position.data!=position.data||
       t->position.data!=position.data||
       i->keys.data!=p->index_keys.data||i->queries.data!=p->iq.data||
       i->inv_freq.data!=p->inv_freq.data||i->rope.data!=p->rope.data||
       i->delta.data!=p->delta.data||s->scores.data!=i->scores.data||
       t->q.data!=p->q.data||t->k.data!=p->k.data||t->v.data!=p->v.data||
       t->k_scales.data!=p->k_scales.data||t->v_scales.data!=p->v_scales.data||
       t->prep_status.data!=p->status.data||t->ids.data!=s->ids.data||
       t->counts.data!=s->counts.data||t->sparse.data!=s->sparse.data||
       t->selection_status.data!=s->status.data||
       g->input.data!=t->out.data||g->projected.data!=p->projected.data||
       g->upstream_status.data!=gate_guard.data)
        return invalid(e,"Qwen4Exp attention stages do not share the required QSA geometry and loans");

    return LIE_OK;
}

static void multi_build(const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_attn_multi_storage_binding *b,lie_cuda_attn_multi_args *m,
    lie_cuda_attn_multi_storage *s) {
    const lie_cuda_attn_multi_binding *base=b->binding;
    *m=(lie_cuda_attn_multi_args){.abi_version=LIE_CUDA_ATTN_MULTI_ABI,
        .struct_bytes=sizeof(*m),.layer=base->layer,.tables=base->tables,
        .device_ints=base->device_ints,.device_pointers=base->device_pointers,
        .positions=base->positions,.prep=a->prep,.index=a->index,
        .selection=a->selection,.attention=a->attention};
    *s=(lie_cuda_attn_multi_storage){LIE_CUDA_ATTN_MULTI_STORAGE_ABI,
        sizeof(*s),m,b->capacities,b->device_capacities};
}
lie_status lie_cuda_qwen4exp_attention_multi_storage_validate(
    const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_attn_multi_storage_binding *b,
    lie_cuda_qwen4exp_attention_sizes *out,lie_error *e) {
    if(!a||!b||(uintptr_t)a%_Alignof(lie_cuda_qwen4exp_attention_args)||
       (uintptr_t)b%_Alignof(lie_cuda_attn_multi_storage_binding)||
       b->abi_version!=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI||b->struct_bytes!=sizeof(*b)||
       !b->binding||(uintptr_t)b->binding%_Alignof(lie_cuda_attn_multi_binding)||
       b->binding->abi_version!=LIE_CUDA_ATTN_MULTI_BINDING_ABI||
       b->binding->struct_bytes!=sizeof(*b->binding))
        return invalid(e,"Invalid Qwen4Exp multi attention binding ABI");
    if(a->mode!=LIE_CUDA_QMM_DECODE||a->tile_rows||a->tile_control.data||a->tile_control.bytes||
       a->prep.context!=a->prep.capacity)
        return invalid(e,"Qwen4Exp multi attention requires decode and fixed full-cohort scratch");
    lie_cuda_qwen4exp_attention_sizes z;
    lie_status st=lie_cuda_qwen4exp_attention_plan(a,&z,e);if(st!=LIE_OK)return st;
    st=check_connections(a,&z,e);if(st!=LIE_OK)return st;
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage storage;
    multi_build(a,b,&m,&storage);
    st=a->upstream_status.data?
        lie_cuda_attn_multi_storage_guard_validate(&storage,a->upstream_status,e):
        lie_cuda_attn_multi_storage_validate(&storage,e);
    if(st!=LIE_OK)return st;
    if(!a->upstream_status.data&&a->upstream_status.bytes)
        return invalid(e,"Invalid empty Qwen4Exp multi attention guard");
    st=projection_validate_multi(a,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_gate_validate(&a->gate,&z.gate,e);if(st!=LIE_OK)return st;
    st=lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(&a->output,
        a->rows,ATTN_WIDTH,a->gate.out,a->branch_output,0,a->stream,
        a->gate.status,a->q8_partials,LIE_CUDA_QMM_DECODE,e);if(st!=LIE_OK)return st;
    const lie_cuda_span outer[]={a->q.encoded,a->k.encoded,a->v.encoded,
        a->index_q.encoded,a->index_k.encoded,a->output.encoded,a->x,
        a->q_projection,a->k_projection,a->v_projection,a->index_q_projection,
        a->index_k_projection,a->gate.out,a->gate.sums,a->gate.status,
        a->branch_output,a->q8_partials,a->upstream_status,
        {(void *)a,sizeof(*a)},{(void *)b,sizeof(*b)}};
    const uint64_t used[]={a->q.encoded.bytes,a->k.encoded.bytes,a->v.encoded.bytes,
        a->index_q.encoded.bytes,a->index_k.encoded.bytes,a->output.encoded.bytes,z.input_bytes,
        z.q_projection_bytes,z.k_projection_bytes,z.v_projection_bytes,z.index_q_projection_bytes,
        z.index_k_projection_bytes,z.gate.out,z.gate.sums,z.gate.status,z.branch_output_bytes,
        a->q8_partials.bytes,a->upstream_status.data?4u:0u,sizeof(*a),sizeof(*b)};
    for(unsigned i=0;i<sizeof(outer)/sizeof(outer[0]);++i) {
        uintptr_t at=(uintptr_t)outer[i].data;
        if(used[i]&&(!at||used[i]>outer[i].bytes||used[i]>UINTPTR_MAX-at))
            return invalid(e,"Invalid Qwen4Exp multi attention outer span");
        for(unsigned j=0;j<i;++j)if(overlap(outer[i],used[i],outer[j],used[j]))
            return invalid(e,"Qwen4Exp multi attention outer loans overlap");
    }
    st=lie_cuda_attn_multi_storage_outer_validate(&storage,
        (lie_cuda_span){(void *)b->binding,sizeof(*b->binding)},outer,used,
        (unsigned)(sizeof(outer)/sizeof(outer[0])),e);
    if(st!=LIE_OK)return st;
    if(!lie_cuda_attn_multi_uses_score_storage(a->prep.capacity))
        z.index.scores=z.selection.scores=0;
    if(out)*out=z;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_multi_storage_enqueue(
    const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_attn_multi_storage_binding *b,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_attention_multi_storage_validate(a,b,NULL,e);
    if(s!=LIE_OK)return s;
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage storage;multi_build(a,b,&m,&storage);
    s=projection_enqueue(a,e);if(s!=LIE_OK)return s;
    s=a->upstream_status.data?lie_cuda_attn_multi_storage_guard_enqueue(&storage,a->upstream_status,e):
        lie_cuda_attn_multi_storage_enqueue(&storage,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_gate_enqueue(&a->gate,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&a->output,
        a->rows,ATTN_WIDTH,a->gate.out,a->branch_output,0,a->stream,
        a->gate.status,a->q8_partials,LIE_CUDA_QMM_DECODE,e);
}

lie_status lie_cuda_qwen4exp_attention_plan(
    const lie_cuda_qwen4exp_attention_args *a,
    lie_cuda_qwen4exp_attention_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_ABI||
       a->struct_bytes!=sizeof(*a) || a->projection_fused>1u || a->mode>LIE_CUDA_QMM_PREFILL||!a->rows||a->rows>65535u||
       a->input_stride!=HIDDEN||!a->stream||
       !q8(&a->q,HIDDEN,Q_WIDTH)||!q8(&a->k,HIDDEN,KV_WIDTH)||
       !q8(&a->v,HIDDEN,KV_WIDTH)||!q8(&a->index_q,HIDDEN,IQ_WIDTH)||
       !q8(&a->index_k,HIDDEN,IK_WIDTH)||!q8(&a->output,ATTN_WIDTH,HIDDEN))
        return invalid(e,"Invalid Qwen4Exp Q8_0 attention weights or geometry");
    const uint32_t linked_qsa_variants=0u
#if LIE_SPARK_QSA_REFINE_PREFILL
        |LIE_CUDA_QWEN4EXP_QSA_REFINE
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE
        |LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE
#endif
#if LIE_SPARK_QSA_NATIVE_SELECT
        |LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT
#endif
        ;
    if((a->qsa_prefill_variants&~linked_qsa_variants)||
       (a->qsa_prefill_variants&&(a->mode!=LIE_CUDA_QMM_PREFILL||a->prep.bits!=8u)))
        return invalid(e,"Invalid Qwen4Exp QSA prefill variant");
    if(a->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint;
        lie_status s=joint_projection(a,&joint,e);if(s!=LIE_OK)return s;
    }
    if((a->tile_rows&&(!span_valid(a->tile_control,8)||a->tile_rows>256u||
                       a->tile_rows>a->rows))||
       (!a->tile_rows&&(a->tile_control.data||a->tile_control.bytes)))
        return invalid(e,"Invalid Qwen4Exp attention tile configuration");
    if(a->prep.abi_version!=LIE_CUDA_ATTN_PREP_ABI||
       a->index.abi_version!=LIE_CUDA_QSA_SCORE_ABI||
       a->selection.abi_version!=LIE_CUDA_QSA_ABI||
       a->attention.abi_version!=LIE_CUDA_ATTENTION_ABI||
       a->gate.abi_version!=LIE_CUDA_ATTN_GATE_ABI)
        return invalid(e,"Invalid Qwen4Exp attention component ABI");
    lie_cuda_qwen4exp_attention_sizes z={0};
    lie_status s=lie_cuda_attn_prep_layout(&a->prep,&z.prep,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qsa_score_layout(&a->index,&z.index,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qsa_select_layout(&a->selection,&z.selection,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attention_storage_layout(&a->attention,a->prep.capacity,&z.attention,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_gate_layout(&a->gate,&z.gate,e);if(s!=LIE_OK)return s;
    if(a->prep.rows!=a->rows||a->prep.stream!=a->stream||
       a->index.rows!=(a->tile_rows?a->tile_rows:a->rows)||
       a->selection.rows!=(a->tile_rows?a->tile_rows:a->rows)||
       a->attention.rows!=(a->tile_rows?a->tile_rows:a->rows)||a->gate.rows!=a->rows||
       a->prep.capacity!=a->index.capacity||a->prep.capacity!=a->selection.capacity||
       a->prep.capacity!=a->attention.capacity||a->prep.context!=a->index.context||
       a->prep.context!=a->selection.context||a->prep.context!=a->attention.context||
       a->prep.bits!=a->attention.bits||a->prep.stream!=a->index.stream||
       a->prep.stream!=a->selection.stream||a->prep.stream!=a->attention.stream||
       a->prep.stream!=a->gate.stream||a->prep.epsilon!=a->index.epsilon||
       a->prep.rope_mode!=a->index.rope_mode||a->prep.section_h!=a->index.section_h||
       a->prep.section_w!=a->index.section_w||a->index.budget!=2048||
       a->selection.budget!=2048||a->selection.ratio!=4)
        return invalid(e,"Qwen4Exp attention component dimensions or policies differ");
    if(a->tile_rows) {
        lie_cuda_qsa_score_args pool=a->index;pool.rows=a->rows;
        pool.position=a->prep.position;
        pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
        lie_cuda_qsa_score_sizes pool_sizes;
        s=lie_cuda_qsa_pool_storage_layout(&pool,a->prep.capacity,&pool_sizes,e);
        if(s!=LIE_OK)return s;
    }
#if LIE_SPARK_QSA_REFINE_PREFILL
    if(refine_tiles(a)) {
        s=lie_cuda_qsa_refine_arena_layout(&a->index,&a->selection,&z.index.scores,e);
        if(s!=LIE_OK)return s;
    }
#endif
    const uint64_t r=a->rows;
    const uint64_t input_elements=(r-1u)*a->input_stride+HIDDEN;
    z.input_bytes=input_elements*2u;
    z.projected_bytes=r*PROJECTED_WIDTH*2u;
    z.q_projection_bytes=r*Q_WIDTH*2u;
    z.k_projection_bytes=z.v_projection_bytes=r*KV_WIDTH*2u;
    z.index_q_projection_bytes=r*IQ_WIDTH*2u;
    z.index_k_projection_bytes=r*IK_WIDTH*2u;
    z.branch_output_bytes=r*HIDDEN*2u;
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_attention_validate(
    const lie_cuda_qwen4exp_attention_args *a,
    lie_cuda_qwen4exp_attention_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_attention_sizes z;
    lie_status s=lie_cuda_qwen4exp_attention_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!span_valid(a->x,z.input_bytes)||
       !span_valid(a->prep.projected,z.projected_bytes)||
       !span_valid(a->q_projection,z.q_projection_bytes)||
       !span_valid(a->k_projection,z.k_projection_bytes)||
       !span_valid(a->v_projection,z.v_projection_bytes)||
       !span_valid(a->index_q_projection,z.index_q_projection_bytes)||
       !span_valid(a->index_k_projection,z.index_k_projection_bytes)||
       !span_valid(a->branch_output,z.branch_output_bytes))
        return invalid(e,"Invalid Qwen4Exp attention input or projection workspace");
    const int guarded=a->upstream_status.data!=NULL;
    if((!guarded&&a->upstream_status.bytes)||
       (guarded&&!span_valid(a->upstream_status,4)))
        return invalid(e,"Invalid Qwen4Exp attention upstream status span");
    lie_cuda_qwen4exp_tensor_view const *weights[]={&a->q,&a->k,&a->v,&a->index_q,&a->index_k};
    s=projection_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_validate(&a->output,a->rows,ATTN_WIDTH,
        a->gate.out,a->branch_output,0,a->stream,a->gate.status,e);if(s!=LIE_OK)return s;
    s=guarded?lie_cuda_attn_prep_guard_validate(&a->prep,a->upstream_status,e):
        lie_cuda_attn_prep_validate(&a->prep,&z.prep,e);if(s!=LIE_OK)return s;
    const uint64_t score_arena_bytes=z.index.scores;
    s=lie_cuda_qsa_score_storage_validate(&a->index,a->prep.capacity,&z.index,e);if(s!=LIE_OK)return s;
    z.index.scores=score_arena_bytes;
    s=lie_cuda_qsa_select_validate(&a->selection,&z.selection,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attention_storage_validate(&a->attention,a->prep.capacity,&z.attention,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_gate_validate(&a->gate,&z.gate,e);if(s!=LIE_OK)return s;
    s=check_connections(a,&z,e);if(s!=LIE_OK)return s;
    if(a->tile_rows) {
        lie_cuda_qsa_score_args pool=a->index;pool.rows=a->rows;
        pool.position=a->prep.position;
        pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
        s=lie_cuda_qsa_pool_storage_guard_validate(&pool,a->prep.capacity,
            a->prep.status,e);if(s!=LIE_OK)return s;
    }
#if LIE_SPARK_QSA_REFINE_PREFILL
    if(refine_tiles(a)) {
        lie_cuda_qsa_score_args q;
        lie_cuda_qsa_select_args sel;
        const uint32_t offset=a->rows-a->rows%256u-256u;
        tile_qsa_args(a,offset,256u,&q,&sel);
        const lie_cuda_span sticky={(uint8_t*)a->tile_control.data+4,4};
        lie_cuda_qsa_refine_args joint;
        s=lie_cuda_qsa_refine_arena_bind(&q,&sel,sticky,&joint,e);
        if(s!=LIE_OK)return s;
    }
#endif

    lie_cuda_span mutable[]={a->x,a->q_projection,a->k_projection,a->v_projection,
        a->index_q_projection,a->index_k_projection,a->prep.projected,a->prep.q,
        a->prep.k,a->prep.v,a->prep.k_scales,a->prep.v_scales,a->prep.iq,
        a->prep.index_keys,a->prep.status,a->index.pooled,a->index.scores,
        a->index.pool_status,a->index.row_status,a->selection.ids,a->selection.counts,
        a->selection.sparse,a->selection.status,a->attention.partial_o,
        a->attention.partial_m,a->attention.partial_l,a->attention.out,
        a->attention.plan_status,a->attention.chunk_status,a->attention.status,
        a->gate.out,a->gate.sums,a->gate.status,a->branch_output,a->tile_control,
        a->q8_partials};
    const uint64_t bytes[]={z.input_bytes,z.q_projection_bytes,z.k_projection_bytes,
        z.v_projection_bytes,z.index_q_projection_bytes,z.index_k_projection_bytes,
        z.projected_bytes,z.prep.q,z.prep.k,z.prep.v,z.prep.k_scales,z.prep.v_scales,
        z.prep.iq,z.prep.index_keys,z.prep.status,z.index.pooled,z.index.scores,
        z.index.pool_status,z.index.row_status,z.selection.ids,z.selection.counts,
        z.selection.sparse,z.selection.status,z.attention.partial_o,z.attention.partial_m,
        z.attention.partial_l,z.gate.input,z.attention.plan_status,
        z.attention.chunk_status,z.attention.status,z.gate.out,z.gate.sums,
        z.gate.status,z.branch_output_bytes,a->tile_rows?8u:0u,a->q8_partials.bytes};
    for(unsigned i=0;i<sizeof(mutable)/sizeof(mutable[0]);++i)
        for(unsigned j=0;j<i;++j)if(overlap(mutable[i],bytes[i],mutable[j],bytes[j]))
            return invalid(e,"Qwen4Exp attention mutable buffers overlap");
    for(unsigned i=0;i<sizeof(mutable)/sizeof(mutable[0]);++i)
        if(overlap(a->output.encoded,a->output.encoded.bytes,mutable[i],bytes[i]))
            return invalid(e,"Qwen4Exp attention output weights overlap a mutable buffer");
    for(unsigned w=0;w<5;++w)for(unsigned i=0;i<sizeof(mutable)/sizeof(mutable[0]);++i)
        if(overlap(weights[w]->encoded,weights[w]->encoded.bytes,mutable[i],bytes[i]))
            return invalid(e,"Qwen4Exp attention weights overlap a mutable buffer");
    for(unsigned w=0;w<6;++w) {
        const lie_cuda_qwen4exp_tensor_view *weight=w<5?weights[w]:&a->output;
        if(overlap(a->x,z.input_bytes,weight->encoded,weight->encoded.bytes))
            return invalid(e,"Qwen4Exp attention input overlaps a source weight");
    }
    const lie_cuda_span constants[]={a->prep.position,a->prep.q_scale,a->prep.k_scale,
        a->prep.i_scale,a->prep.inv_freq,a->prep.rope,a->prep.delta,a->index.scale};
    const uint64_t constant_bytes[]={z.prep.position,z.prep.q_scale,z.prep.k_scale,
        z.prep.i_scale,z.prep.inv_freq,z.prep.rope,z.prep.delta,z.index.scale};
    for(unsigned c=0;c<sizeof(constants)/sizeof(constants[0]);++c) {
        for(unsigned i=0;i<sizeof(mutable)/sizeof(mutable[0]);++i)
            if(overlap(constants[c],constant_bytes[c],mutable[i],bytes[i]))
                return invalid(e,"Qwen4Exp attention constant overlaps a mutable buffer");
        for(unsigned w=0;w<6;++w) {
            const lie_cuda_qwen4exp_tensor_view *weight=w<5?weights[w]:&a->output;
            if(overlap(constants[c],constant_bytes[c],weight->encoded,weight->encoded.bytes))
                return invalid(e,"Qwen4Exp attention constant overlaps a source weight");
        }
    }
    if(guarded) {
        for(unsigned i=0;i<sizeof(mutable)/sizeof(mutable[0]);++i)
            if(overlap(a->upstream_status,4,mutable[i],bytes[i]))
                return invalid(e,"Qwen4Exp attention upstream status overlaps a mutable buffer");
        for(unsigned c=0;c<sizeof(constants)/sizeof(constants[0]);++c)
            if(overlap(a->upstream_status,4,constants[c],constant_bytes[c]))
                return invalid(e,"Qwen4Exp attention upstream status overlaps a constant");
        for(unsigned w=0;w<6;++w) {
            const lie_cuda_qwen4exp_tensor_view *weight=w<5?weights[w]:&a->output;
            if(overlap(a->upstream_status,4,weight->encoded,weight->encoded.bytes))
                return invalid(e,"Qwen4Exp attention upstream status overlaps a source weight");
        }
    }
    if(a->tile_rows) {
        const lie_cuda_span statuses[]={a->prep.position,a->prep.status,
            a->index.pool_status,a->index.row_status,a->selection.status,
            a->attention.status};
        const uint64_t sizes[]={z.prep.position,z.prep.status,z.index.pool_status,
            z.index.row_status,z.selection.status,z.attention.status};
        for(unsigned i=0;i<sizeof(statuses)/sizeof(statuses[0]);++i)
            if(overlap(a->tile_control,8,statuses[i],sizes[i]))
                return invalid(e,"Qwen4Exp attention tile control overlaps a position or status loan");
    }
    if(out)*out=z;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_attention_enqueue(
    const lie_cuda_qwen4exp_attention_args *a,lie_error *e) {
    lie_cuda_qwen4exp_attention_sizes z;
    lie_status s=lie_cuda_qwen4exp_attention_validate(a,&z,e);if(s!=LIE_OK)return s;
    s=projection_enqueue(a,e);if(s!=LIE_OK)return s;
    s=a->upstream_status.data?lie_cuda_attn_prep_guard_enqueue(&a->prep,
        a->upstream_status,e):lie_cuda_attn_prep_enqueue(&a->prep,e);
    if(s!=LIE_OK)return s;
    if(a->tile_rows) {
        lie_cuda_attn_block_args control={.abi_version=LIE_CUDA_ATTN_BLOCK_ABI,
            .struct_bytes=sizeof(lie_cuda_attn_block_args),.prep=a->prep,
            .index=a->index,.selection=a->selection,.attention=a->attention,
            .tile_rows=a->tile_rows,.tile_control=a->tile_control};
        lie_cuda_qsa_score_args pool=a->index;pool.rows=a->rows;
        pool.position=a->prep.position;
        pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
        s=lie_cuda_qsa_pool_storage_guarded_enqueue(&pool,a->prep.capacity,
            a->prep.status,e);if(s!=LIE_OK)return s;
        lie_cuda_span sticky={(uint8_t*)a->tile_control.data+4,4};
        uint32_t previous=0;
        for(uint32_t at=0;at<a->rows;) {
            uint32_t n=a->rows-at;if(n>a->tile_rows)n=a->tile_rows;
            s=lie_cuda_attn_tile_control(&control,at,previous,0,e);if(s!=LIE_OK)return s;
            lie_cuda_qsa_score_args q;
            lie_cuda_qsa_select_args sel;
            tile_qsa_args(a,at,n,&q,&sel);
#if LIE_SPARK_QSA_REFINE_PREFILL
            if((a->qsa_prefill_variants&LIE_CUDA_QWEN4EXP_QSA_REFINE)&&
               lie_cuda_qsa_refine_prefill_regime(a->mode,n,q.context,q.capacity)) {
                lie_cuda_qsa_refine_args joint;
                s=lie_cuda_qsa_refine_arena_bind(&q,&sel,sticky,&joint,e);
                if(s==LIE_OK)s=lie_cuda_qsa_refine_enqueue(&joint,e);
            } else
#endif
            {
#if LIE_SPARK_QSA_NATIVE_SCORE
                if(a->qsa_prefill_variants&LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE)
                    s=lie_cuda_qsa_fullwarp_rows_enqueue(&q,a->prep.capacity,sticky,e);
                else
#endif
                s=lie_cuda_qsa_rows_storage_guarded_enqueue(&q,a->prep.capacity,sticky,e);
                if(s!=LIE_OK)return s;
#if LIE_SPARK_QSA_NATIVE_SELECT
                if(a->qsa_prefill_variants&LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT)
                    s=lie_cuda_qsa_register_select_enqueue(&sel,q.pool_status,q.row_status,e);
                else
#endif
                s=lie_cuda_qsa_select_guarded_enqueue(&sel,q.pool_status,q.row_status,e);
            }
            if(s!=LIE_OK)return s;
            lie_cuda_attention_args attn=a->attention;attn.rows=n;
            attn.context=q.context;attn.position=q.position;
            attn.q=window(a->prep.q,(uint64_t)at*ATTN_WIDTH*2u,(uint64_t)n*ATTN_WIDTH*2u);
            attn.out=window(a->attention.out,(uint64_t)at*ATTN_WIDTH*2u,(uint64_t)n*ATTN_WIDTH*2u);
            s=lie_cuda_attention_storage_enqueue(&attn,a->prep.capacity,e);
            if(s!=LIE_OK)return s;
            at+=n;previous=n;
        }
        s=lie_cuda_attn_tile_control(&control,a->rows,previous,1,e);
        if(s!=LIE_OK)return s;
    } else {
        s=lie_cuda_qsa_score_storage_guarded_enqueue(&a->index,a->prep.capacity,
            a->prep.status,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qsa_select_guarded_enqueue(&a->selection,a->index.pool_status,
            a->index.row_status,e);if(s!=LIE_OK)return s;
        s=lie_cuda_attention_storage_enqueue(&a->attention,a->prep.capacity,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_attn_gate_enqueue(&a->gate,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&a->output,
        a->rows,ATTN_WIDTH,a->gate.out,a->branch_output,0,a->stream,
        a->gate.status,a->q8_partials,a->mode,e);
}
