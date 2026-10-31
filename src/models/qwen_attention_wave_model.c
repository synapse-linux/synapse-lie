/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention_wave_model.h"
bool lie_qwen_attention_wave_model_eligible(const lie_qwen_attention_wave_model_request *r) {
    if(!r||!r->ordinary_prefill||r->rows!=2048||!r->sparse||r->last_only||
       !r->mask_words||r->mask_words>2050||
       r->rows>r->scratch_rows||r->start_pos>r->context_capacity||
       r->rows>r->context_capacity-r->start_pos||
       r->start_pos>262144-r->rows)return false;
    lie_qwen_attention_plan plan;
    return lie_qwen_attention_wmma_plan(r->rows,r->start_pos,r->heads,r->kv_heads,
        r->head_dim,r->ratio,r->mask_words,true,false,false,&plan,NULL)&&
        plan.late_v&&plan.mask_capacity==2048;
}
