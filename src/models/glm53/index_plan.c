/* SPDX-License-Identifier: MIT */
#include "index_plan.h"
#include <stdio.h>
lie_status lie_glm53_index_plan_make(uint32_t context,uint32_t position,
    uint32_t tokens,lie_glm53_index_plan *out,lie_error *e) {
    if(!out || !context || context>1048576 || !tokens || tokens>2048 ||
       position>=context || tokens>context-position) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash causal selection geometry");
        return LIE_INVALID;
    }
    lie_glm53_index_plan p={0};
    p.context=context;p.position=position;p.tokens=tokens;
    p.score_stride=context/4?context/4:1;
    p.first_pools=(position+1)/4;p.last_pools=(position+tokens)/4;
    p.strategy=position+tokens<=2048?GLM_INDEX_DENSE:
        p.last_pools<=8192?GLM_INDEX_RADIX_8192:
        p.last_pools<=16384?GLM_INDEX_RADIX_16384:
        p.last_pools<=32768?GLM_INDEX_RADIX_32768:GLM_INDEX_RADIX_STREAM;
    p.threads=p.last_pools<=16384?256:512;
    p.score_bytes=(size_t)tokens*p.score_stride*4;
    p.selected_bytes=(size_t)tokens*2051*4;
    *out=p;return LIE_OK;
}
