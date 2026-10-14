/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_guard.h"
#include <stdio.h>

static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    return n && m && (uintptr_t)a.data<(uintptr_t)b.data+m && (uintptr_t)b.data<(uintptr_t)a.data+n;
}
void lie_cuda_attn_prefill_storage_spans(const lie_cuda_attn_block_args *a,uint32_t capacity,lie_cuda_span spans[46],uint64_t bytes[46]) {
    lie_cuda_attn_block_spans(a,spans,bytes);
    lie_cuda_attn_prep_args prep=a->prep;prep.capacity=capacity;
    lie_cuda_attn_prep_sizes ps;lie_cuda_attn_prep_layout(&prep,&ps,NULL);
    lie_cuda_qsa_score_sizes qs;lie_cuda_qsa_score_storage_layout(&a->index,capacity,&qs,NULL);
    lie_cuda_attention_sizes ts;lie_cuda_attention_storage_layout(&a->attention,capacity,&ts,NULL);
    bytes[9]=ps.k;bytes[10]=ps.v;bytes[11]=ps.k_scales;bytes[12]=ps.v_scales;bytes[14]=ps.index_keys;
    bytes[16]=qs.pooled;bytes[18]=a->prep.capacity>2048?qs.scores:0;
    bytes[25]=ts.partial_o;bytes[26]=ts.partial_m;bytes[27]=ts.partial_l;
}
lie_status lie_cuda_attn_block_prefill_storage_validate(const lie_cuda_attn_block_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    if(!a || (uintptr_t)a%_Alignof(lie_cuda_attn_block_args) || a->abi_version!=LIE_CUDA_ATTN_BLOCK_ABI || a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid prefill storage block ABI");
    if((!guard.data && guard.bytes) || a->input.mode!=1 || a->output.output_f32 || !a->tile_rows ||
       a->tile_rows!=(a->prep.rows<256?a->prep.rows:256) || a->prep.rope_mode || a->index.rope_mode)
        return bad(e,"Prefill storage requires original text windows and BF16 projection");
    lie_cuda_attn_prep_args prep=a->prep;prep.capacity=capacity;
    lie_cuda_attn_prep_sizes ps;lie_status st=lie_cuda_attn_prep_validate(&prep,&ps,e);if(st!=LIE_OK)return st;
    lie_cuda_qsa_score_sizes qs;st=lie_cuda_qsa_score_storage_layout(&a->index,capacity,&qs,e);if(st!=LIE_OK)return st;
    lie_cuda_qsa_select_sizes ks;st=lie_cuda_qsa_select_layout(&a->selection,&ks,e);if(st!=LIE_OK)return st;
    lie_cuda_attention_sizes ts;st=lie_cuda_attention_storage_validate(&a->attention,capacity,&ts,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_block_storage_base_validate(a,guard.data?&guard:NULL,e);if(st!=LIE_OK)return st;
    lie_cuda_span p[46];uint64_t n[46];lie_cuda_attn_prefill_storage_spans(a,capacity,p,n);
    for(unsigned i=0;i<46;++i) {
        uintptr_t at=(uintptr_t)p[i].data;
        /* Prefill QMM ignores sums, but the layer keeps its HC connection.
         * The HC owner validates that loan; preserve the QMM mode contract. */
        if(i==39 && !n[i])continue;
        if(!n[i]) { if(at || p[i].bytes)return bad(e,"Unused prefill storage span must be empty");continue; }
        if(!at || at%4 || n[i]>p[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-at)return bad(e,"Invalid prefill storage span");
        if(overlap(p[i],n[i],(lie_cuda_span){(void*)a,sizeof(*a)},sizeof(*a)))return bad(e,"Prefill operand overlaps its HOST descriptor");
        for(unsigned j=0;j<i;++j)if(overlap(p[i],n[i],p[j],n[j]))return bad(e,"Prefill canonical operands overlap");
    }
    const lie_cuda_span duplicates[]={a->index.keys,a->index.queries,a->index.inv_freq,a->index.position,a->selection.scores,
        a->selection.position,a->attention.position,a->attention.q,a->attention.k,a->attention.v,a->attention.k_scales,
        a->attention.v_scales,a->attention.prep_status,a->attention.ids,a->attention.counts,a->attention.sparse,a->attention.selection_status};
    const uint64_t used[]={qs.keys,qs.queries,qs.inv_freq,4,n[18],4,4,ts.q,ts.k,ts.v,ts.k_scales,ts.v_scales,4,ts.ids,ts.counts,ts.sparse,ts.selection_status};
    for(unsigned i=0;i<17;++i) {
        uintptr_t at=(uintptr_t)duplicates[i].data;
        if(!used[i]) { if(at || duplicates[i].bytes)return bad(e,"Unused duplicate prefill span must be empty"); }
        else if(!at || at%4 || used[i]>duplicates[i].bytes || used[i]>UINTPTR_MAX-at)return bad(e,"Invalid duplicate prefill span");
    }
    const unsigned caches[]={9,10,11,12,14,16};
    for(unsigned i=0;i<6;++i)if(p[caches[i]].bytes!=n[caches[i]])return bad(e,"Prefill cache loan differs from actual extent");
    const unsigned cache_duplicates[]={0,8,9,10,11};
    for(unsigned i=0;i<5;++i)if(duplicates[cache_duplicates[i]].bytes!=used[cache_duplicates[i]])return bad(e,"Duplicate prefill cache extent differs");
    if(a->prep.capacity>2048) {
        st=lie_cuda_qsa_score_storage_validate(&a->index,capacity,&qs,e);if(st!=LIE_OK)return st;
        st=lie_cuda_qsa_select_validate(&a->selection,&ks,e);if(st!=LIE_OK)return st;
    }
    if(guard.data) {
        st=lie_cuda_guard_spans(guard,p,n,46,e);if(st!=LIE_OK)return st;
        if(overlap(guard,4,(lie_cuda_span){(void*)a,sizeof(*a)},sizeof(*a)))return bad(e,"Prefill guard overlaps its HOST descriptor");
    }
    return LIE_OK;
}
