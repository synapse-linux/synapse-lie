/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::attn_block order. The existing
 * LIE CUDA numerical bodies supply the pinned attention and QSA operations. */
#include "lie/cuda_modelopt_attn.h"
#include "cuda_attn_internal.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_span rows(lie_cuda_span source,uint32_t at,uint32_t count,uint64_t stride) {
    return (lie_cuda_span){(char*)source.data+(uint64_t)at*stride,(uint64_t)count*stride};
}
lie_status lie_cuda_modelopt_attn_validate(const lie_cuda_modelopt_attn_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_ATTN_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->weights ||
       a->weights->kind!=LIE_QWEN_ATTENTION || a->prefill>1)
        return invalid(e,"Invalid ModelOpt attention branch request");
    lie_cuda_modelopt_face_sizes input,output;
    lie_cuda_attn_prep_sizes prep;
    lie_cuda_qsa_score_sizes index;
    lie_cuda_qsa_select_sizes selection;
    lie_cuda_attention_sizes attention;
    lie_cuda_attn_gate_sizes gate;
    lie_status s=lie_cuda_modelopt_face_validate(&a->input,&input,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_prep_validate(&a->prep,&prep,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qsa_score_validate(&a->index,&index,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qsa_select_validate(&a->selection,&selection,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attention_validate(&a->attention,&attention,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_gate_validate(&a->gate,&gate,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_validate(&a->output,&output,e);if(s!=LIE_OK)return s;
    uint32_t tile=a->tile_rows?a->tile_rows:a->prep.rows;
    uintptr_t control=(uintptr_t)a->tile_control.data;
    if(!tile || tile>a->prep.rows ||
       (a->prefill && a->tile_rows!=(a->prep.rows<256?a->prep.rows:256)) ||
       (a->tile_rows && (!a->prefill || tile>256 ||
        !control || control%4 || a->tile_control.bytes<8 || control>UINTPTR_MAX-8)) ||
       (!a->tile_rows && (control || a->tile_control.bytes)))
        return invalid(e,"Invalid ModelOpt attention prompt tile");
    if(a->input.face!=&a->weights->input ||
       a->output.face!=&a->weights->output ||
       a->input.face->rows!=13952 || a->output.face->columns!=6144 ||
       a->input.m!=a->prep.rows || a->output.m!=a->prep.rows ||
       a->gate.rows!=a->prep.rows ||
       tile!=a->index.rows || tile!=a->selection.rows || tile!=a->attention.rows ||
       a->output.face->rows!=a->input.face->columns ||
       a->input.prefill!=a->prefill || a->output.prefill!=a->prefill ||
       a->input.stream!=a->prep.stream || a->output.stream!=a->prep.stream ||
       a->index.stream!=a->prep.stream || a->selection.stream!=a->prep.stream ||
       a->attention.stream!=a->prep.stream || a->gate.stream!=a->prep.stream ||
       a->prep.capacity!=a->index.capacity ||
       a->prep.capacity!=a->selection.capacity ||
       a->prep.capacity!=a->attention.capacity ||
       a->prep.context!=a->index.context ||
       a->prep.context!=a->selection.context ||
       a->prep.context!=a->attention.context ||
       a->prep.epsilon!=a->index.epsilon ||
       a->prep.rope_mode!=a->index.rope_mode ||
       a->prep.section_h!=a->index.section_h ||
       a->prep.section_w!=a->index.section_w ||
       a->prep.bits!=a->attention.bits ||
       a->index.budget!=2048 || a->selection.budget!=2048 ||
       a->selection.ratio!=4 ||
       a->input.output.data!=a->prep.projected.data ||
       a->gate.projected.data!=a->prep.projected.data ||
       a->gate.input.data!=a->attention.out.data ||
       a->output.x.data!=a->gate.out.data ||
       a->index.position.data!=(a->tile_rows?a->tile_control.data:a->prep.position.data) ||
       a->selection.position.data!=a->index.position.data ||
       a->attention.position.data!=a->index.position.data ||
       a->index.keys.data!=a->prep.index_keys.data ||
       a->index.queries.data!=a->prep.iq.data ||
       a->index.inv_freq.data!=a->prep.inv_freq.data ||
       a->index.rope.data!=a->prep.rope.data ||
       a->index.delta.data!=a->prep.delta.data ||
       a->selection.scores.data!=a->index.scores.data ||
       a->attention.q.data!=a->prep.q.data ||
       a->attention.k.data!=a->prep.k.data ||
       a->attention.v.data!=a->prep.v.data ||
       a->attention.k_scales.data!=a->prep.k_scales.data ||
       a->attention.v_scales.data!=a->prep.v_scales.data ||
       a->attention.prep_status.data!=a->prep.status.data ||
       a->attention.selection_status.data!=a->selection.status.data ||
       a->attention.ids.data!=a->selection.ids.data ||
       a->attention.counts.data!=a->selection.counts.data ||
       a->attention.sparse.data!=a->selection.sparse.data ||
       a->gate.upstream_status.data!=
           (a->tile_rows?(char*)a->tile_control.data+4:a->attention.status.data) ||
       a->prep.q_scale.data!=a->weights->parameter[0].data ||
       a->prep.k_scale.data!=a->weights->parameter[1].data ||
       a->prep.i_scale.data!=a->weights->parameter[2].data ||
       a->index.scale.data!=a->weights->parameter[3].data)
        return invalid(e,"ModelOpt attention stages or resident weights differ");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_attn_enqueue(const lie_cuda_modelopt_attn_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_attn_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_enqueue(&a->input,e);if(s!=LIE_OK)return s;
    s=lie_cuda_attn_prep_enqueue(&a->prep,e);if(s!=LIE_OK)return s;
    const uint32_t qsa=a->prep.capacity>2048;
    if(a->tile_rows) {
        lie_cuda_attn_block_args control={.prep=a->prep,.index=a->index,.selection=a->selection,
            .attention=a->attention,.gate=a->gate,.tile_rows=a->tile_rows,
            .tile_control=a->tile_control};
        lie_cuda_span sticky={(char*)a->tile_control.data+4,4};
        if(qsa) {
            lie_cuda_qsa_score_args pool=a->index;
            pool.rows=a->prep.rows;pool.position=a->prep.position;
            pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
            s=lie_cuda_qsa_pool_guarded_enqueue(&pool,a->prep.status,e);
        } else s=lie_cuda_attn_prefill_dense_reset_enqueue(&control,e);
        if(s!=LIE_OK)return s;
        uint32_t previous=0;
        for(uint32_t at=0;at<a->prep.rows;) {
            uint32_t n=a->prep.rows-at;if(n>a->tile_rows)n=a->tile_rows;
            s=lie_cuda_attn_tile_control(&control,at,previous,0,e);if(s!=LIE_OK)return s;
            lie_cuda_qsa_score_args q=a->index;q.rows=n;
            q.queries=rows(a->prep.iq,at,n,4*128*2);
            q.context=a->index.context-a->prep.rows+at+n;
            lie_cuda_qsa_select_args selection=a->selection;
            selection.rows=n;selection.context=q.context;
            lie_cuda_attention_args attention=a->attention;
            attention.rows=n;attention.context=q.context;
            attention.q=rows(a->prep.q,at,n,6144*2);
            attention.out=rows(a->attention.out,at,n,6144*2);
            if(qsa) {
                s=lie_cuda_qsa_rows_guarded_enqueue(&q,sticky,e);if(s!=LIE_OK)return s;
                s=lie_cuda_qsa_select_guarded_enqueue(&selection,q.pool_status,q.row_status,e);if(s!=LIE_OK)return s;
            }
            s=lie_cuda_attention_enqueue(&attention,e);if(s!=LIE_OK)return s;
            at+=n;previous=n;
        }
        s=lie_cuda_attn_tile_control(&control,a->prep.rows,previous,1,e);if(s!=LIE_OK)return s;
    } else {
        if(qsa) {
            s=lie_cuda_qsa_score_guarded_enqueue(&a->index,a->prep.status,e);if(s!=LIE_OK)return s;
            s=lie_cuda_qsa_select_guarded_enqueue(&a->selection,a->index.pool_status,
                a->index.row_status,e);if(s!=LIE_OK)return s;
        } else {
            lie_cuda_attn_block_args control={.prep=a->prep,.index=a->index,
                .selection=a->selection};
            s=lie_cuda_attn_prefill_dense_reset_enqueue(&control,e);if(s!=LIE_OK)return s;
        }
        s=lie_cuda_attention_enqueue(&a->attention,e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_attn_gate_enqueue(&a->gate,e);if(s!=LIE_OK)return s;
    return lie_cuda_modelopt_face_enqueue(&a->output,e);
}
