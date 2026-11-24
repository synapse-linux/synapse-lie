/* SPDX-License-Identifier: MIT */
#include "iq2-real-route-fixture.h"
#include <string.h>

static uint32_t random_word(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

bool lie_iq2_real_fixture_make(const uint32_t *counts, uint32_t ordinal,
                              uint32_t gather_mode, lie_iq2_real_fixture *out) {
    if (!counts || !out || !ordinal || ordinal>48 || gather_mode>1) return false;
    lie_iq2_real_fixture result={0};
    if (!lie_qwen_route_prepare(counts,LIE_IQ2_REAL_EXPERTS,LIE_IQ2_REAL_TOKENS,
        LIE_IQ2_REAL_USED,true,result.map,LIE_IQ2_REAL_MAP,&result.route,
        &result.map_tiles) || !result.route.mixed) return false;
    uint16_t permutation[LIE_IQ2_REAL_TOKENS];
    for (uint32_t i=0;i<LIE_IQ2_REAL_TOKENS;++i) permutation[i]=(uint16_t)i;
    uint32_t seed=0xbad34651u ^ ordinal;
    if (gather_mode) {
        for (uint32_t i=LIE_IQ2_REAL_TOKENS-1;i>0;--i) {
            uint32_t j=random_word(&seed)%(i+1);
            uint16_t swap=permutation[i];permutation[i]=permutation[j];permutation[j]=swap;
        }
    }
    uint32_t cursor=0,at=0;
    for (uint32_t e=0;e<LIE_IQ2_REAL_EXPERTS;++e) {
        uint32_t padded=(counts[e]+15u)/16u*16u;
        result.bounds[e]=(int32_t)at;
        for (uint32_t local=0;local<padded;++local) {
            int32_t input=-1,output=-1;
            if (local<counts[e]) {
                output=(int32_t)(LIE_IQ2_REAL_SLOTS-1u-cursor++);
                uint32_t base=((uint32_t)output+ordinal*17u)%LIE_IQ2_REAL_TOKENS;
                input=gather_mode ? permutation[base] :
                    (int32_t)(((uint32_t)output*37u+ordinal*17u)%LIE_IQ2_REAL_TOKENS);
                result.expert_for_slot[output]=(uint16_t)e;
                result.input_for_slot[output]=(uint16_t)input;
            }
            result.rows_in[at]=input;result.rows_out[at]=output;++at;
        }
    }
    result.bounds[LIE_IQ2_REAL_EXPERTS]=(int32_t)at;
    result.padded_rows=at;
    /* The original mixed encoder validated counts<=tokens and total slots;
     * consequently padded rows fit the fixed slots+15*experts bound. */
    if (cursor!=LIE_IQ2_REAL_SLOTS || at>LIE_IQ2_REAL_PADDED) return false;
    memcpy(out,&result,sizeof(result));
    return true;
}
