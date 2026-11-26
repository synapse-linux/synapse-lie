/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention.h"
#include <limits.h>
bool lie_qwen_attention_fused_qkv_select(const lie_qwen_fused_qkv_request *r) {
    if(!r || r->projections_ready || r->matrix.rows<1024 ||
       r->matrix.rows>r->max_batch)return false;
    lie_qwen_dense_route route;
    if(lie_qwen_dense_route_make(&r->matrix,&route,NULL)!=LIE_OK ||
       route!=LIE_QWEN_DENSE_Q8_F16)return false;
    return r->matrix.m==13312 && r->matrix.k==2560 &&
        r->heads==24 && r->kv_heads==2 && r->head_dim==256 &&
        r->rotary_dim==64;
}
bool lie_qwen_attention_fixed_surface_select(
        const lie_qwen_fused_qkv_request *r, bool ordinary_prefill) {
    return ordinary_prefill && r && r->matrix.prefill &&
        r->matrix.rows==2048 && lie_qwen_attention_fused_qkv_select(r);
}
lie_qwen_attention_host_route lie_qwen_attention_host_route_make(
        uint32_t rows,uint32_t max_context,uint32_t ratio,
        bool prefill,bool sparse,bool last_only) {
    lie_qwen_attention_host_route route={0};
    route.prefer_wmma=lie_qwen_matrix_rows(prefill,rows);
    route.split_scalar=!route.prefer_wmma;
    if(sparse) {
        const uint32_t blocks=(max_context+ratio-1)/ratio;
        route.max_blocks=(blocks+31)/32*32;
        route.first_query=last_only?(rows-1)/16*16:0;
    }
    return route;
}
bool lie_qwen_attention_sparse_admit(uint64_t end,uint32_t ratio,
        uint32_t token_budget,lie_qwen_attention_sparse_mode mode) {
    return (mode==LIE_QWEN_ATTENTION_DRAFT||ratio>0)&&end>token_budget;
}
static bool span(uint64_t rows,uint64_t columns,size_t bytes) {
    return !columns||rows<=SIZE_MAX/bytes/columns;
}
bool lie_qwen_attention_prepare_plan(uint32_t rows,uint32_t stride,
        uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t rotary,
        bool prefill,lie_qwen_attention_plan *out) {
    uint64_t all_heads=(uint64_t)heads+kv_heads;
    /* heads == 0 is the predictor's packed K/V-only preparation. */
    if(!out||!dim||dim>256||!rotary||rotary>dim||rotary%2||!kv_heads||
       all_heads>UINT32_MAX||2*all_heads*dim>stride||!span(rows,stride,4))return false;
    lie_qwen_attention_plan p={0};p.noop=rows==0;
    p.heads_per_block=!prefill&&rows<32?1:4;
    p.launch=(lie_qwen_launch_grid){rows,(uint32_t)((all_heads+p.heads_per_block-1)/p.heads_per_block),1,256};
    *out=p;return true;
}
bool lie_qwen_attention_scalar_plan(uint32_t rows,uint32_t heads,
        uint32_t kv_heads,uint32_t dim,uint32_t ratio,uint32_t splits,
        bool has_partials,lie_qwen_attention_plan *out) {
    if(!out||!rows||!heads||!kv_heads||heads%kv_heads||dim!=256||!ratio||
       !span(rows,(uint64_t)heads*dim,4))return false;
    uint32_t z=has_partials?(splits?splits:1):1;
    if(!span((uint64_t)rows*heads,(uint64_t)z*(dim+2),4))return false;
    lie_qwen_attention_plan p={0};p.launch=(lie_qwen_launch_grid){heads,rows,z,256};
    if(z>1)p.merge=(lie_qwen_launch_grid){heads,rows,1,256};
    *out=p;return true;
}
bool lie_qwen_attention_wmma_plan(uint32_t rows,uint32_t start,
        uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t ratio,
        uint32_t mask_words,bool sparse,bool last_only,bool long_workspace,
        lie_qwen_attention_plan *out,lie_attention_refusal *refusal) {
    if(refusal)*refusal=LIE_ATTENTION_REFUSAL_NONE;
    if(!out||heads!=24||kv_heads!=2||dim!=256||ratio!=4||!rows) {
        if(refusal)*refusal=LIE_ATTENTION_REFUSAL_GEOMETRY;
        return false;
    }
    lie_qwen_attention_plan p={0};p.sparse=sparse;p.mask_capacity=2048;
    if(sparse&&!lie_attention_mask_span_fits(start,rows,ratio,mask_words,2048)) {
        if(!long_workspace||!lie_attention_mask_span_fits(start,rows,ratio,mask_words,8192)) {
            if(refusal)*refusal=LIE_ATTENTION_REFUSAL_MASK_PITCH;
            return false;
        }
        p.mask_capacity=8192;
    }
    uint32_t query_rows=sparse?4:16;
    p.first_query_group=last_only?(rows-1)/query_rows:0;
    p.late_v=sparse&&start>=65536;
    p.ordered_dense_k16=!sparse && !last_only && start==0 && rows==2048;
    p.launch=(lie_qwen_launch_grid){(uint32_t)(((uint64_t)rows+query_rows-1)/query_rows-p.first_query_group),sparse?2:12,1,256};
    *out=p;return true;
}
