/* SPDX-License-Identifier: MIT */
#include "session_ops.h"

#if LIE_GLM53_BATCH_PREFILL
lie_status lie_glm53_session_decode_heads(lie_glm53_session *s,unsigned layer,
    lie_glm53_role role,buffer *out,const buffer *input,lie_error *e) {
    unsigned k=role==LIE_GLM53_ATTN_K_B?256:512,m=role==LIE_GLM53_ATTN_K_B?512:256;
    const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,role);
    if((role!=LIE_GLM53_ATTN_K_B && role!=LIE_GLM53_ATTN_V_B) || !t ||
       t->rank!=3 || t->type!=8 || t->ne[0]!=k || t->ne[1]!=m || t->ne[2]!=64)
        return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode head binding");
#if LIE_GLM53_FUSED_DECODE && LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE
    return observed_matrix(s,role,GLM53_LAUNCH_DECODE_HEADS,
        lie_glm53_gpu_qwen_decode_heads(s->gpu,out,s->batch[GB_SCRATCH],
            s->weights[layer][role],input,k,m,e));
#else
    /* The fused Qwen head kernel requires an active submission scope. The
     * generic path also permits a matched measurement with fusion disabled. */
    return observed_matrix(s,role,GLM53_MATRIX_GENERIC,
        lie_glm53_gpu_matvec(s->gpu,out,s->weights[layer][role],t->type,
            k,m,64,0,input,0,e));
#endif
}
#if LIE_GLM53_FUSED_DECODE && LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE
lie_status lie_glm53_session_decode_experts(lie_glm53_session *s,unsigned layer,lie_error *e) {
    const lie_glm53_role roles[]={LIE_GLM53_FFN_GATE_EXPS,
        LIE_GLM53_FFN_UP_EXPS,LIE_GLM53_FFN_DOWN_EXPS};
    const buffer *weights[3];
    for(unsigned i=0;i<3;++i) {
        const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,roles[i]);
        if(!t || t->rank!=3 || t->type!=(i==2?10u:16u) ||
           t->ne[0]!=(i==2?2048u:4096u) || t->ne[1]!=(i==2?4096u:2048u) ||
           t->ne[2]!=288)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode expert binding");
        weights[i]=s->weights[layer][roles[i]];
    }
    lie_status launched=lie_glm53_gpu_qwen_decode_experts(s->gpu,s->batch,s->ffn,
        s->ff_shared,s->norm,s->route_ids,s->route_weights,weights,e);
    if(launched==LIE_OK)for(unsigned i=0;i<3;++i)
        observed_matrix(s,roles[i],GLM53_LAUNCH_DECODE_EXPERTS,launched);
    return launched;
}
#endif
#endif
