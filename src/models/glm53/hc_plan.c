/* SPDX-License-Identifier: MIT */
#include "hc_plan.h"

lie_glm53_hc_plan lie_glm53_hc_plan_make(lie_glm53_hc_request request) {
    lie_glm53_hc_plan plan={0};
    plan.fn=request.ffn?LIE_GLM53_HC_FFN_FN:LIE_GLM53_HC_ATTN_FN;
    plan.scale=request.ffn?LIE_GLM53_HC_FFN_SCALE:LIE_GLM53_HC_ATTN_SCALE;
    plan.base=request.ffn?LIE_GLM53_HC_FFN_BASE:LIE_GLM53_HC_ATTN_BASE;
    plan.norm=request.ffn?LIE_GLM53_FFN_NORM:LIE_GLM53_ATTN_NORM;
    plan.mode=request.decode?
        request.fused_decode?GLM53_HC_FUSED_DECODE:
        request.split_collapse_decode?GLM53_HC_SPLIT_COLLAPSE_DECODE:
        GLM53_HC_REGULAR:
        request.fused_prefill?GLM53_HC_FUSED_PREFILL:GLM53_HC_REGULAR;
    plan.apply_fused_prefill=!request.decode && request.apply_fused_prefill &&
        request.tokens>=257;
    return plan;
}
