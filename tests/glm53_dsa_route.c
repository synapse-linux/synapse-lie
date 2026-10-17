/* SPDX-License-Identifier: MIT */
/* Pure host dispatch fixture: no model payload or GPU launch. */
#include "../src/models/glm53/dsa_route.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM DSA route check failed at line %d\n",__LINE__);exit(1); \
}} while(0)

static void prefill(uint32_t position,uint32_t tokens,bool capture,
    bool project,bool diagnostic,lie_glm53_dsa_attention_route attention) {
    const lie_glm53_dsa_route route=lie_glm53_dsa_route_make(
        (lie_glm53_dsa_request){.position=position,.tokens=tokens,
            .capture_state_history=capture});
    CHECK(route.project_index==project);
    CHECK(route.diagnostic_sparse==diagnostic);
    CHECK(route.attention==attention);
    CHECK(!route.decode_index && !route.decode_heads);
}

int main(void) {
    /* Dense MHA owns only windows of 17..2048 tokens entirely within 2K. */
    prefill(0,17,false,false,false,GLM53_DSA_DENSE_MHA);
    prefill(2031,17,true,false,false,GLM53_DSA_DENSE_MHA);
    prefill(2032,16,false,false,false,GLM53_DSA_REGULAR);
    prefill(2032,17,false,true,true,GLM53_DSA_SPARSE);
    prefill(2032,17,true,true,true,GLM53_DSA_VERIFY);
    /* Verify takes precedence over sparse, but the diagnostic remains on. */
    prefill(2047,2,true,true,false,GLM53_DSA_VERIFY);
    prefill(2047,1,true,false,false,GLM53_DSA_REGULAR);
    prefill(2048,1,true,true,false,GLM53_DSA_REGULAR);
    prefill(4096,17,false,true,true,GLM53_DSA_SPARSE);
    prefill(4096,17,true,true,true,GLM53_DSA_VERIFY);
    prefill(4096,1,true,true,false,GLM53_DSA_REGULAR);
    prefill(4096,4096,false,true,true,GLM53_DSA_SPARSE);
    const lie_glm53_dsa_route inconsistent=lie_glm53_dsa_route_make(
        (lie_glm53_dsa_request){.position=0,.tokens=17,
            .optimized_decode=true,.split_decode=true});
    CHECK(inconsistent.attention==GLM53_DSA_DENSE_MHA);
    CHECK(!inconsistent.decode_index && !inconsistent.decode_heads);

    for(unsigned split=0;split<2;++split)
    for(unsigned optimized=0;optimized<2;++optimized)
    for(unsigned capture=0;capture<2;++capture) {
        const lie_glm53_dsa_route route=lie_glm53_dsa_route_make(
            (lie_glm53_dsa_request){.position=2048,.tokens=1,
                .decode=true,.optimized_decode=optimized,
                .split_decode=split,.capture_state_history=capture});
        CHECK(route.project_index);
        CHECK(route.decode_index==optimized && route.decode_heads==optimized);
        CHECK(route.attention==(split?GLM53_DSA_SPLIT_DECODE:
            GLM53_DSA_REGULAR));
        CHECK(!route.diagnostic_sparse);
    }
    printf("GLM DSA host route fixture: %u checks pass; no GPU or model forward\n",
        checks);
    return 0;
}
