/* SPDX-License-Identifier: MIT */
/* Pure host-route fixture: no model payload or GPU launch. */
#include "../src/models/glm53/hc_plan.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM HC route check failed at line %d\n",__LINE__);exit(1); \
}} while(0)

static void roles(bool ffn,lie_glm53_hc_plan plan) {
    CHECK(plan.fn==(ffn?LIE_GLM53_HC_FFN_FN:LIE_GLM53_HC_ATTN_FN));
    CHECK(plan.scale==(ffn?LIE_GLM53_HC_FFN_SCALE:LIE_GLM53_HC_ATTN_SCALE));
    CHECK(plan.base==(ffn?LIE_GLM53_HC_FFN_BASE:LIE_GLM53_HC_ATTN_BASE));
    CHECK(plan.norm==(ffn?LIE_GLM53_FFN_NORM:LIE_GLM53_ATTN_NORM));
}
int main(void) {
    for(unsigned ffn=0;ffn<2;++ffn)
    for(unsigned fused=0;fused<2;++fused)
    for(unsigned split=0;split<2;++split) {
        lie_glm53_hc_request r={.decode=true,.ffn=ffn,
            .tokens=1,.fused_decode=fused,.split_collapse_decode=split,
            .fused_prefill=true,.apply_fused_prefill=true};
        lie_glm53_hc_plan p=lie_glm53_hc_plan_make(r);
        roles(ffn,p);
        CHECK(p.mode==(fused?GLM53_HC_FUSED_DECODE:
            split?GLM53_HC_SPLIT_COLLAPSE_DECODE:GLM53_HC_REGULAR));
        CHECK(!p.apply_fused_prefill);
    }
    const uint32_t tokens[]={1,256,257,2048};
    for(unsigned ffn=0;ffn<2;++ffn)
    for(unsigned fused=0;fused<2;++fused)
    for(unsigned apply=0;apply<2;++apply)
    for(unsigned i=0;i<sizeof(tokens)/sizeof(tokens[0]);++i) {
        lie_glm53_hc_request r={.ffn=ffn,.tokens=tokens[i],
            .fused_prefill=fused,.apply_fused_prefill=apply};
        lie_glm53_hc_plan p=lie_glm53_hc_plan_make(r);
        roles(ffn,p);
        CHECK(p.mode==(fused?GLM53_HC_FUSED_PREFILL:GLM53_HC_REGULAR));
        CHECK(p.apply_fused_prefill==(apply && tokens[i]>=257));
    }
    printf("GLM HC host route fixture: %u checks pass; no GPU or model forward\n",checks);
    return 0;
}
