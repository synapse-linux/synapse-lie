/* SPDX-License-Identifier: MIT */
/* Included in the C17 session. Shapes/ownership remain LIE's contracts. */
static lie_status decode_experts(lie_glm53_session *s,unsigned layer,lie_error *e) {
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
    return lie_glm53_gpu_qwen_decode_experts(s->gpu,s->batch,s->ffn,
        s->ff_shared,s->norm,s->route_ids,s->route_weights,weights,e);
}
