/* SPDX-License-Identifier: MIT */
#include "session_ops.h"

lie_status lie_glm53_session_matrix(lie_glm53_session *s,unsigned layer,lie_glm53_role role,buffer *out,const buffer *x,unsigned bank,lie_error *e) {
    const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,role);
    if(!t || t->rank<2 || t->rank>3)return fail(e,LIE_BACKEND_FAILED,"Missing GLM matrix binding");
    const buffer *w=layer==LIE_GLM53_GLOBAL_LAYER?s->global[role]:s->weights[layer][role];
    if(!s->matrix_catalog.valid[role])
        return fail(e,LIE_BACKEND_FAILED,"Missing GLM matrix selection plan");
    lie_glm53_matrix_plan plan=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][role];
    plan.bank=bank;
#if LIE_GLM53_BATCH_PREFILL
    if(plan.variant==GLM53_MATRIX_HC_DECODE) {
        if(bank)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode mHC binding");
        return observed_matrix(s,role,GLM53_MATRIX_HC_DECODE,
            lie_glm53_gpu_hc_decode(s->gpu,out,w,x,e));
    }
#if LIE_GLM53_QWEN_PROJECTIONS_DECODE
    if(plan.variant==GLM53_MATRIX_LOWRANK_DECODE) {
        if(bank)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode low-rank binding");
        return observed_matrix(s,role,GLM53_MATRIX_LOWRANK_DECODE,
            lie_glm53_gpu_qwen_matvec(s->gpu,out,s->qwen_scratch,w,
                plan.gguf_type,plan.k,plan.m,plan.experts,bank,x,1,e));
    }
#endif
#endif
#if LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE
    if(plan.variant==GLM53_MATRIX_QWEN_DECODE_BATCH1) {
        const lie_glm53_qwen_projection p={out,w,plan.gguf_type,plan.m,
            plan.experts,plan.bank,1};
        return observed_matrix(s,role,GLM53_MATRIX_QWEN_DECODE_BATCH1,
            lie_glm53_gpu_qwen_matvecs_decode(s->gpu,s->qwen_scratch,x,
                plan.k,&p,1,e));
    }
    if(plan.variant==GLM53_MATRIX_QWEN_SINGLE)
        return observed_matrix(s,role,GLM53_MATRIX_QWEN_SINGLE,
            lie_glm53_gpu_qwen_matvec(s->gpu,out,s->qwen_scratch,w,
                plan.gguf_type,plan.k,plan.m,plan.experts,plan.bank,x,
                plan.decode_split,e));
#endif
    return observed_matrix(s,role,GLM53_MATRIX_GENERIC,
        lie_glm53_gpu_matvec(s->gpu,out,w,plan.gguf_type,plan.k,plan.m,
            plan.experts,plan.bank,x,0,e));
}
lie_status lie_glm53_session_matrix_pair(lie_glm53_session *s,unsigned layer,
    lie_glm53_role a,lie_glm53_role b,buffer *out_a,buffer *out_b,
    const buffer *x,unsigned bank,lie_error *e) {
#if LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE
    const lie_gguf_tensor *ta=lie_glm53_weight(s->model,layer,a);
    const lie_gguf_tensor *tb=lie_glm53_weight(s->model,layer,b);
    if(!ta || !tb || !s->matrix_catalog.valid[a] || !s->matrix_catalog.valid[b])
        return fail(e,LIE_BACKEND_FAILED,"Missing GLM paired matrix binding");
    lie_glm53_matrix_plan first=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][a];
    lie_glm53_matrix_plan second=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][b];
    first.bank=bank;second.bank=bank;
    lie_glm53_matrix_pair_plan plan;
    lie_status planned_status=lie_glm53_matrix_pair_plan_from_resolved(
        &first,&second,s->phase==LIE_GLM53_DECODE,&plan,e);
    if(planned_status!=LIE_OK)return planned_status;
    if(plan.variant==GLM53_MATRIX_QWEN_PAIR_DECODE ||
       plan.variant==GLM53_MATRIX_QWEN_PAIR_PREFILL) {
        const lie_glm53_qwen_projection p[2]={
            {out_a,s->weights[layer][a],plan.first.gguf_type,plan.first.m,
                plan.first.experts,bank,1},
            {out_b,s->weights[layer][b],plan.second.gguf_type,plan.second.m,
                plan.second.experts,bank,1}};
        lie_status status=plan.variant==GLM53_MATRIX_QWEN_PAIR_DECODE?
            lie_glm53_gpu_qwen_matvecs_decode(s->gpu,s->qwen_scratch,x,plan.first.k,p,2,e):
            lie_glm53_gpu_qwen_matvecs(s->gpu,s->qwen_scratch,x,plan.first.k,p,2,e);
        if(status==LIE_OK) {
            observed_matrix(s,a,plan.variant,status);
            observed_matrix(s,b,plan.variant,status);
        }
        return status;
    }
#endif
    lie_status status=lie_glm53_session_matrix(s,layer,a,out_a,x,bank,e);
    return status==LIE_OK?lie_glm53_session_matrix(s,layer,b,out_b,x,bank,e):status;
}
