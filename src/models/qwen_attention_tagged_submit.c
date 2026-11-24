/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_attention_tagged_model.h"
#include "lie/hip_qwen_attention.h"
bool lie_qwen_attention_tagged_model_eligible(const lie_qwen_attention_model_request *r) {
    lie_qwen_attention_plan plan;
    return lie_qwen_attention_model_prefill_plan(r,&plan);
}
bool lie_qwen_attention_tagged_model_submit(const lie_qwen_attention_model_request *r,
        const lie_qwen_attention_view *v,bool candidate,void *stream) {
    lie_qwen_attention_view_plan plan;
    if(!lie_qwen_attention_model_view_plan(r,v,&plan))return false;
    if(!lie_hip_qwen_attention_tagged_resident(plan.native.late_v))return false;
    if(candidate)return lie_diag_attention_qk_tagged_submit(v,stream)==0;
    return lie_hip_qwen_attention_wmma(v->q,v->gate,v->k,v->v,v->mask,v->mask_words,
        v->out,v->rows,v->start_pos,24,2,256,4,stream,v->last_only,NULL);
}
bool lie_qwen_attention_tagged_model_submit_automatic(const lie_qwen_attention_model_request *r,
        const lie_qwen_attention_view *v,void *stream) {
#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT
    return lie_qwen_attention_tagged_model_submit(r,v,true,stream);
#else
    (void)r;(void)v;(void)stream;
    return false;
#endif
}
