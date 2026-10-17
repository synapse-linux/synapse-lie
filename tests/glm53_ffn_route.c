/* SPDX-License-Identifier: MIT */
/* Pure host route fixture: expert payload and GPU operations are absent. */
#include "../src/models/glm53/ffn_route.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM FFN route check failed at line %d\n",__LINE__);exit(1); \
}} while(0)

int main(void) {
    const uint32_t layers[]={0,1,2,3,44,45};
    for(unsigned i=0;i<sizeof(layers)/sizeof(layers[0]);++i)
    for(unsigned decode=0;decode<2;++decode)
    for(unsigned batch=0;batch<2;++batch)
    for(unsigned fused=0;fused<2;++fused) {
        const lie_glm53_ffn_mode mode=lie_glm53_ffn_route_make(
            (lie_glm53_ffn_request){.layer=layers[i],.decode=decode,
                .batch=batch,.fused_decode=fused});
        const lie_glm53_ffn_mode expected=layers[i]<3?GLM53_FFN_DENSE:
            batch?GLM53_FFN_ROUTED_BATCH:
            decode && fused?GLM53_FFN_ROUTED_FUSED_DECODE:
            GLM53_FFN_ROUTED_SCALAR;
        CHECK(mode==expected);
    }
    printf("GLM FFN host route fixture: %u checks pass; no GPU or model forward\n",
        checks);
    return 0;
}
