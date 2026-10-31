/* SPDX-License-Identifier: MIT */
/* Private shared C17 submission owner. Numerical device objects are retained. */
#include "lie/hip_qwen_attention_wave_model.h"
#include "lie/hip_qwen_attention.h"
bool lie_qwen_attention_wave_model_submit(const lie_qwen_attention_wave_model_request *r,
        const lie_qwen_attention_view *v,bool candidate,void *stream) {
    lie_qwen_attention_view_plan plan;
    if(!lie_qwen_attention_wave_model_eligible(r)||!v||r->rows!=v->rows||
       r->start_pos!=v->start_pos||r->mask_words!=v->mask_words||
       r->last_only!=v->last_only||r->sparse!=(v->mask!=NULL)||
       !lie_qwen_attention_view_plan_make(v,4,&plan)||!plan.native.late_v)return false;
    if(!lie_hip_qwen_attention_wave_staging_resident())return false;
    if(candidate)return lie_diag_attention_wave_staging_submit(v,stream)==0;
    return lie_hip_qwen_attention_wmma(v->q,v->gate,v->k,v->v,v->mask,v->mask_words,
        v->out,v->rows,v->start_pos,24,2,256,4,stream,v->last_only,NULL);
}
