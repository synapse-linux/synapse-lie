/* SPDX-License-Identifier: MIT */
#include "matrix_plan.h"
#include <stdio.h>

static lie_status invalid(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Invalid GLM matrix binding geometry");
    return LIE_BACKEND_FAILED;
}
static bool qwen_type(uint32_t type) {
    return type==GLM53_GGUF_Q8_0 || type==GLM53_GGUF_Q2_K ||
        type==GLM53_GGUF_Q4_K || type==GLM53_GGUF_IQ2_XXS;
}
lie_status lie_glm53_matrix_plan_make(const lie_glm53_matrix_request *request,
    lie_glm53_matrix_plan *out,lie_error *e) {
    if(!request || !out || !request->tensor ||
       (unsigned)request->role>=LIE_GLM53_ROLE_COUNT)return invalid(e);
    const lie_gguf_tensor *t=request->tensor;
    if((t->rank!=2 && t->rank!=3) || !t->ne[0] || !t->ne[1] ||
       t->ne[0]>UINT32_MAX || t->ne[1]>UINT32_MAX ||
       (t->rank==3 && (!t->ne[2] || t->ne[2]>UINT32_MAX)))return invalid(e);
    lie_glm53_matrix_plan plan={0};
    plan.gguf_type=t->type;
    plan.k=(uint32_t)t->ne[0];
    plan.m=(uint32_t)t->ne[1];
    plan.experts=t->rank==3?(uint32_t)t->ne[2]:1;
    plan.bank=request->bank;
    plan.decode=request->decode;
    plan.decode_split=request->decode &&
        request->role==LIE_GLM53_FFN_DOWN_EXPS?4:1;
    const bool hc_role=request->role==LIE_GLM53_HC_ATTN_FN ||
        request->role==LIE_GLM53_HC_FFN_FN;
    const bool lowrank_role=request->role==LIE_GLM53_KDA_F_B ||
        request->role==LIE_GLM53_KDA_G_B;
    if(request->decode && request->batch_prefill_enabled && hc_role) {
        if(t->rank!=2 || t->type!=GLM53_GGUF_BF16 ||
           plan.k!=16384 || plan.m!=24)return invalid(e);
        plan.reason=GLM53_MATRIX_SELECTED;
        plan.variant=GLM53_MATRIX_HC_DECODE;
        *out=plan;
        return LIE_OK;
    }
    if(request->decode && request->batch_prefill_enabled &&
       request->qwen_decode_enabled && lowrank_role) {
        if(t->rank!=2 || t->type!=GLM53_GGUF_Q8_0 ||
           plan.k!=128 || plan.m!=8192)return invalid(e);
        plan.reason=GLM53_MATRIX_SELECTED;
        plan.variant=GLM53_MATRIX_LOWRANK_DECODE;
        *out=plan;
        return LIE_OK;
    }
    const bool enabled=request->decode?request->qwen_decode_enabled:
        request->qwen_prefill_enabled;
    if(!enabled)plan.reason=GLM53_MATRIX_PROFILE_DISABLED;
    else if(!qwen_type(t->type))plan.reason=GLM53_MATRIX_STORAGE_UNSUPPORTED;
    else if(plan.k%256)plan.reason=GLM53_MATRIX_K_UNALIGNED;
    else {
        plan.reason=GLM53_MATRIX_SELECTED;
        plan.variant=request->decode && t->type==GLM53_GGUF_Q8_0?
            GLM53_MATRIX_QWEN_DECODE_BATCH1:GLM53_MATRIX_QWEN_SINGLE;
    }
    *out=plan;
    return LIE_OK;
}
lie_status lie_glm53_matrix_pair_plan_make(const lie_glm53_matrix_request *a,
    const lie_glm53_matrix_request *b,lie_glm53_matrix_pair_plan *out,
    lie_error *e) {
    if(!out || !a || !b || a->decode!=b->decode || a->bank!=b->bank ||
       a->qwen_prefill_enabled!=b->qwen_prefill_enabled ||
       a->qwen_decode_enabled!=b->qwen_decode_enabled ||
       a->batch_prefill_enabled!=b->batch_prefill_enabled)return invalid(e);
    lie_glm53_matrix_pair_plan plan={0};
    lie_status status=lie_glm53_matrix_plan_make(a,&plan.first,e);
    if(status!=LIE_OK)return status;
    status=lie_glm53_matrix_plan_make(b,&plan.second,e);
    if(status!=LIE_OK)return status;
    lie_glm53_matrix_pair_plan combined;
    status=lie_glm53_matrix_pair_plan_from_resolved(&plan.first,&plan.second,
        a->decode,&combined,e);
    if(status!=LIE_OK)return status;
    *out=combined;
    return LIE_OK;
}
lie_status lie_glm53_matrix_pair_plan_from_resolved(
    const lie_glm53_matrix_plan *a,const lie_glm53_matrix_plan *b,
    bool decode,lie_glm53_matrix_pair_plan *out,lie_error *e) {
    if(!a || !b || !out || a->bank!=b->bank ||
       a->decode!=decode || b->decode!=decode)return invalid(e);
    lie_glm53_matrix_pair_plan plan={0};
    plan.first=*a;plan.second=*b;
    if(plan.first.variant==GLM53_MATRIX_GENERIC ||
       plan.second.variant==GLM53_MATRIX_GENERIC ||
       plan.first.variant==GLM53_MATRIX_HC_DECODE ||
       plan.second.variant==GLM53_MATRIX_HC_DECODE ||
       plan.first.variant==GLM53_MATRIX_LOWRANK_DECODE ||
       plan.second.variant==GLM53_MATRIX_LOWRANK_DECODE)
        plan.reason=GLM53_MATRIX_PAIR_MEMBER_FALLBACK;
    else if(plan.first.k!=plan.second.k)
        plan.reason=GLM53_MATRIX_PAIR_K_MISMATCH;
    else {
        plan.reason=GLM53_MATRIX_SELECTED;
        plan.variant=decode?GLM53_MATRIX_QWEN_PAIR_DECODE:
            GLM53_MATRIX_QWEN_PAIR_PREFILL;
    }
    *out=plan;
    return LIE_OK;
}
bool lie_glm53_kda_qkv_half_binding_matches(const lie_gguf_tensor *q,
    const lie_gguf_tensor *k,const lie_gguf_tensor *v) {
    return q && k && v &&
        q->rank==2 && k->rank==2 && v->rank==2 &&
        q->type==GLM53_GGUF_Q4_K && k->type==GLM53_GGUF_Q4_K &&
        v->type==GLM53_GGUF_Q8_0 &&
        q->ne[0]==4096 && k->ne[0]==4096 && v->ne[0]==4096 &&
        q->ne[1]==8192 && k->ne[1]==8192 && v->ne[1]==8192;
}
lie_glm53_kda_prefill_route lie_glm53_kda_prefill_route_make(uint32_t tokens,
    bool half_qkv_enabled,bool chunk_enabled) {
    return (lie_glm53_kda_prefill_route){
        .half_qkv=half_qkv_enabled && tokens>=512,
        .chunk=chunk_enabled && tokens>=512};
}
bool lie_glm53_kda_packed_output_binding_matches(const lie_gguf_tensor *output) {
    return output && output->type==GLM53_GGUF_Q8_0 && output->rank==2 &&
        output->ne[0]==8192 && output->ne[1]==4096;
}
lie_status lie_glm53_kda_qkv_group_plan_make(const lie_gguf_tensor *q,
    const lie_gguf_tensor *k,const lie_gguf_tensor *v,bool decode,
    bool enabled,bool *grouped,lie_error *e) {
    if(!grouped)return invalid(e);
    *grouped=decode && enabled &&
        lie_glm53_kda_qkv_half_binding_matches(q,k,v);
    return LIE_OK;
}
lie_status lie_glm53_kda_lowrank_group_plan_make(const lie_gguf_tensor *fa,
    const lie_gguf_tensor *beta,const lie_gguf_tensor *ga,bool decode,
    bool enabled,bool *grouped,lie_error *e) {
    if(!grouped)return invalid(e);
    *grouped=decode && enabled && fa && beta && ga &&
        fa->rank==2 && beta->rank==2 && ga->rank==2 &&
        fa->type==GLM53_GGUF_Q8_0 && beta->type==GLM53_GGUF_Q8_0 &&
        ga->type==GLM53_GGUF_Q8_0 &&
        fa->ne[0]==4096 && beta->ne[0]==4096 && ga->ne[0]==4096 &&
        fa->ne[1]==128 && beta->ne[1]==64 && ga->ne[1]==128;
    return LIE_OK;
}
lie_status lie_glm53_matrix_catalog_make(
    const lie_gguf_tensor *const roles[LIE_GLM53_ROLE_COUNT],
    const lie_glm53_matrix_profile *profile,lie_glm53_matrix_catalog *out,
    lie_error *e) {
    if(!roles || !profile || !out)return invalid(e);
    lie_glm53_matrix_catalog catalog={0};
    for(unsigned role=0;role<LIE_GLM53_ROLE_COUNT;++role) {
        const lie_gguf_tensor *t=roles[role];
        if(!t || (t->rank!=2 && t->rank!=3))continue;
        for(unsigned phase=0;phase<2;++phase) {
            const lie_glm53_matrix_request request={t,(lie_glm53_role)role,
                0,phase==1,profile->qwen_prefill_enabled,
                profile->qwen_decode_enabled,profile->batch_prefill_enabled};
            lie_status status=lie_glm53_matrix_plan_make(&request,
                &catalog.plans[phase][role],e);
            if(status!=LIE_OK)return status;
        }
        catalog.valid[role]=1;
    }
    lie_status status=lie_glm53_kda_qkv_group_plan_make(
        roles[LIE_GLM53_KDA_Q],roles[LIE_GLM53_KDA_K],
        roles[LIE_GLM53_KDA_V],true,
        profile->kda_qkv_group_enabled && profile->qwen_decode_enabled,
        &catalog.kda_qkv_grouped,e);
    if(status!=LIE_OK)return status;
    *out=catalog;
    return LIE_OK;
}
lie_status lie_glm53_matrix_catalog_from_model(const lie_glm53_model *model,
    const lie_glm53_matrix_profile *profile,lie_glm53_matrix_catalog *out,
    lie_error *e) {
    if(!model || !profile || !out)return invalid(e);
    const lie_gguf_tensor *roles[LIE_GLM53_ROLE_COUNT]={0};
    for(unsigned role=0;role<LIE_GLM53_ROLE_COUNT;++role) {
        const lie_glm53_role id=(lie_glm53_role)role;
        roles[role]=lie_glm53_weight(model,LIE_GLM53_GLOBAL_LAYER,id);
        for(unsigned layer=0;!roles[role] && layer<LIE_GLM53_LAYERS;++layer)
            roles[role]=lie_glm53_weight(model,layer,id);
    }
    return lie_glm53_matrix_catalog_make(roles,profile,out,e);
}
lie_glm53_batch_matrix_route lie_glm53_batch_matrix_route_make(
    const lie_glm53_batch_matrix_request *request) {
    if(!request || !request->tensor ||
       (unsigned)request->role>=LIE_GLM53_ROLE_COUNT)
        return GLM53_BATCH_UNSUPPORTED;
    const lie_gguf_tensor *t=request->tensor;
    const bool direct=t->rank==2 && !request->routed && !request->unique;
    if(t->type==GLM53_GGUF_Q8_0 && direct) {
        if(request->q8_recon_enabled && request->tokens>=1024 &&
           ((t->ne[0]==4096 && t->ne[1]==8192) ||
            (t->ne[0]==8192 && t->ne[1]==4096)))
            return GLM53_BATCH_Q8_RECON;
        return GLM53_BATCH_Q8_DENSE;
    }
    if(qwen_type(t->type) && !(t->ne[0]%256)) {
        if((request->routed && (t->rank!=3 || t->ne[2]!=288)) ||
           (!request->routed && t->rank!=2))
            return GLM53_BATCH_INVALID_BANK;
        return GLM53_BATCH_QWEN_MMQ;
    }
    if(!direct)return GLM53_BATCH_UNSUPPORTED;
    if(t->type==GLM53_GGUF_BF16)
        return request->bf16_matrix_enabled && request->tokens>=32?
            GLM53_BATCH_BF16_MATRIX:GLM53_BATCH_BF16_DIRECT;
    if(t->type==0 && request->role==LIE_GLM53_FFN_GATE_INP &&
       t->ne[0]==4096 && t->ne[1]==288)
        return request->router_matrix_enabled && request->tokens>=32?
            GLM53_BATCH_ROUTER_MATRIX:GLM53_BATCH_ROUTER_DIRECT;
    return GLM53_BATCH_UNSUPPORTED;
}
lie_glm53_batch_matrix_pair_route lie_glm53_batch_matrix_pair_route_make(
    const lie_gguf_tensor *a,const lie_gguf_tensor *b,bool routed) {
    if(!routed && a && b && a->type==GLM53_GGUF_Q8_0 &&
       b->type==GLM53_GGUF_Q8_0 && a->rank==2 && b->rank==2 &&
       a->ne[0]==b->ne[0] && a->ne[1]==b->ne[1])
        return GLM53_BATCH_PAIR_Q8_DENSE;
    return GLM53_BATCH_PAIR_QWEN_MMQ;
}
bool lie_glm53_heads_binding_make(lie_glm53_role role,
    const lie_gguf_tensor *tensor,lie_glm53_heads_binding *out) {
    if((role!=LIE_GLM53_ATTN_K_B && role!=LIE_GLM53_ATTN_V_B) ||
       !tensor || !out)return false;
    const uint32_t k=role==LIE_GLM53_ATTN_K_B?256:512;
    const uint32_t m=role==LIE_GLM53_ATTN_K_B?512:256;
    if(tensor->type!=GLM53_GGUF_Q8_0 || tensor->rank!=3 ||
       tensor->ne[0]!=k || tensor->ne[1]!=m || tensor->ne[2]!=64)
        return false;
    *out=(lie_glm53_heads_binding){k,m};
    return true;
}
bool lie_glm53_compact_expert_binding_matches(lie_glm53_role role,
    const lie_gguf_tensor *tensor) {
    if(!tensor || tensor->rank!=3 || tensor->ne[2]!=288)return false;
    if(role==LIE_GLM53_FFN_DOWN_EXPS)
        return tensor->type==GLM53_GGUF_Q2_K &&
            tensor->ne[0]==2048 && tensor->ne[1]==4096;
    if(role==LIE_GLM53_FFN_GATE_EXPS || role==LIE_GLM53_FFN_UP_EXPS)
        return tensor->type==GLM53_GGUF_IQ2_XXS &&
            tensor->ne[0]==4096 && tensor->ne[1]==2048;
    return false;
}
