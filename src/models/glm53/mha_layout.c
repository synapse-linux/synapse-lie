/* SPDX-License-Identifier: MIT */
#include "mha_internal.h"
#include <stdio.h>
#include <string.h>
int lie_glm53_mha_eligible(uint32_t position,uint32_t tokens) {
    return tokens>16 && tokens<=2048 && position<=2048-tokens;
}
lie_status lie_glm53_mha_plan_make(uint32_t position,uint32_t tokens,
    lie_glm53_mha_plan *out,lie_error *e) {
    if(!out || !lie_glm53_mha_eligible(position,tokens)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash dense attention window");
        return LIE_INVALID;
    }
    lie_glm53_mha_plan p;memset(&p,0,sizeof(p));
    p.position=position;p.tokens=tokens;p.prefix=position+tokens;
    p.query_bytes=(size_t)tokens*64*256*4;
    p.cache_bytes=(size_t)p.prefix*64*256*2;
    p.weight_bytes=(size_t)64*256*512/32*34;
    p.expanded_weight_bytes=(size_t)64*256*512*2;
    p.projection_offset=p.expanded_weight_bytes;
    p.workspace_bytes=p.projection_offset+(size_t)p.prefix*64*256*4;
    *out=p;return LIE_OK;
}
