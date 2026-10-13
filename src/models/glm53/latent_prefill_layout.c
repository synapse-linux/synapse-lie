/* SPDX-License-Identifier: MIT */
#include "latent_prefill_internal.h"
#include <stdio.h>
#include <string.h>
int lie_glm53_latent_prefill_eligible(uint32_t position,uint32_t tokens) {
    return tokens>16 && tokens<=4096 && position<=1048576-tokens &&
        position+tokens>2048;
}
lie_status lie_glm53_latent_prefill_plan_make(uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_glm53_latent_prefill_plan *out,lie_error *e) {
    if(!out || !capacity || capacity>1048576 || position>=capacity ||
       tokens>capacity-position || !lie_glm53_latent_prefill_eligible(position,tokens)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash sparse prefill window");
        return LIE_INVALID;
    }
    lie_glm53_latent_prefill_plan p;memset(&p,0,sizeof(p));
    p.position=position;p.tokens=tokens;p.capacity=capacity;
    p.slice_tokens=tokens<64?tokens:64;
    p.score_stride=2112; /* 2051 selected slots, padded to a 64-key tile. */
    p.query_bytes=(size_t)tokens*64*512*4;
    p.latent_bytes=(size_t)capacity*512*2;
    p.selected_bytes=(size_t)tokens*2051*4;
    p.score_offset=(size_t)p.slice_tokens*64*512*2;
    p.stats_offset=p.score_offset+(size_t)p.slice_tokens*64*p.score_stride*4;
    p.workspace_bytes=p.stats_offset+(size_t)p.slice_tokens*64*2*4;
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
    p.prob_offset=p.workspace_bytes;
    p.workspace_bytes=p.prob_offset+(size_t)p.slice_tokens*64*p.score_stride*2;
#endif
    *out=p;return LIE_OK;
}
