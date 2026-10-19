/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_SESSION_OPS_H
#define LIE_GLM53_SESSION_OPS_H
#include "session_state.h"
#include "hc_plan.h"
#include "dsa_route.h"
#include "ffn_route.h"
#include <stdio.h>

/* Private session operations shared by the one-token and batched prefill
 * translation units. Public model and core contracts remain unchanged. */
static inline lie_status fail(lie_error *e, lie_status s,
                              const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static inline lie_status observed_matrix(lie_glm53_session *s,
    lie_glm53_role role,unsigned route,lie_status status) {
    if(status==LIE_OK)
        lie_glm53_dispatch_observe(s->dispatch_observer,
            s->phase==LIE_GLM53_DECODE,role,route);
    return status;
}

lie_status lie_glm53_session_matrix(lie_glm53_session *s,unsigned layer,
    lie_glm53_role role,buffer *out,const buffer *x,unsigned bank,lie_error *e);
lie_status lie_glm53_session_matrix_pair(lie_glm53_session *s,unsigned layer,
    lie_glm53_role a,lie_glm53_role b,buffer *out_a,buffer *out_b,
    const buffer *x,unsigned bank,lie_error *e);
lie_status lie_glm53_session_dsa_state(lie_glm53_session *s,unsigned layer,
    buffer *latent,buffer *pool,buffer *tail,uint32_t position,lie_error *e);
lie_status lie_glm53_session_feed_forward(lie_glm53_session *s,unsigned layer,
    lie_error *e);
lie_status lie_glm53_session_decode_heads(lie_glm53_session *s,unsigned layer,
    lie_glm53_role role,buffer *out,const buffer *input,lie_error *e);
#if LIE_GLM53_FUSED_DECODE && LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE
lie_status lie_glm53_session_decode_experts(lie_glm53_session *s,unsigned layer,
    lie_error *e);
#endif
lie_status lie_glm53_session_mtp_prime_batch(lie_glm53_session *s,
    uint32_t position,uint32_t count,lie_error *e);
lie_status lie_glm53_session_prefill_batch(lie_glm53_session *s,
    const int32_t *tokens,size_t count,float *logits,float *mtp_position_logits,
    int32_t *mtp_target_tokens,float *mtp_target_hidden,int capture,lie_error *e);
#endif
