/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention_model.h"
bool lie_qwen_attention_model_prefill_plan(const lie_qwen_attention_model_request *r,lie_qwen_attention_plan *out) {
    if(!r||!out||!r->ordinary_prefill||r->rows!=2048||!r->sparse||r->last_only||
       !r->mask_words||r->mask_words>2050||r->rows>r->scratch_rows||
       r->start_pos>r->context_capacity||r->rows>r->context_capacity-r->start_pos||
       r->start_pos>262144-r->rows)return false;
    lie_qwen_attention_plan p;
    if(!lie_qwen_attention_wmma_plan(r->rows,r->start_pos,r->heads,r->kv_heads,
        r->head_dim,r->ratio,r->mask_words,true,false,false,&p,NULL)||p.mask_capacity!=2048)return false;
    *out=p;return true;
}
bool lie_qwen_attention_model_view_plan(const lie_qwen_attention_model_request *r,
        const lie_qwen_attention_view *v,lie_qwen_attention_view_plan *out) {
    lie_qwen_attention_plan p;
    if(!out||!lie_qwen_attention_model_prefill_plan(r,&p)||!v||r->rows!=v->rows||
       r->start_pos!=v->start_pos||r->mask_words!=v->mask_words||r->last_only!=v->last_only||
       r->sparse!=(v->mask!=NULL))return false;
    return lie_qwen_attention_view_plan_make(v,4,out);
}
