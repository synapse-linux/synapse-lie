/* SPDX-License-Identifier: MIT */
#include "qwen_routed_internal.h"
#include <stdio.h>
#ifndef LIE_GLM53_IQ2_PAIR_ADAPTIVE
#define LIE_GLM53_IQ2_PAIR_ADAPTIVE 0
#endif
#ifndef LIE_GLM53_IQ2_PAIR_BN128
#define LIE_GLM53_IQ2_PAIR_BN128 0
#endif
#ifndef LIE_GLM53_Q2_DOWN_BN64_PACKED
#define LIE_GLM53_Q2_DOWN_BN64_PACKED 0
#endif

static size_t reserve(size_t *cursor,size_t bytes) {
    const size_t offset=(*cursor+255u)&~(size_t)255u;
    *cursor=offset+bytes;return offset;
}
lie_status lie_glm53_routed_plan_make(uint32_t t,uint32_t h,uint32_t f,
    uint32_t e,uint32_t s,lie_glm53_routed_plan *out,lie_error *error) {
    if(!out || !t || t>4096 || !h || h>16384 || h%256 || !f ||
       f>8192 || f%256 || e<2 || e>288 || !s || s>8 || s>e) {
        if(error)snprintf(error->message,sizeof(error->message),
            "Invalid Flash compact expert geometry");
        return LIE_INVALID;
    }
    lie_glm53_routed_plan p={0};
    p.tokens=t;p.hidden=h;p.ff=f;p.experts=e;p.slots=s;p.assignments=t*s;
    p.compact_rows=p.assignments+15*e;
#if LIE_GLM53_Q2_DOWN_BN64_PACKED
    p.down_tile=p.assignments>=16*e?64:16;
#else
    p.down_tile=p.assignments>=16*e?48:16;
#endif
#if LIE_GLM53_IQ2_PAIR_ADAPTIVE
    const uint32_t wide_pair_tile=64;
#elif LIE_GLM53_IQ2_PAIR_BN128
    const uint32_t wide_pair_tile=128;
#elif LIE_GLM53_IQ2_PAIR80
    const uint32_t wide_pair_tile=80;
#else
    const uint32_t wide_pair_tile=64;
#endif
#if LIE_GLM53_Q2_DOWN_BN64_PACKED
    p.pair_tile=t>=1024 && p.down_tile==64?wide_pair_tile:p.down_tile;
#else
    p.pair_tile=t>=1024 && p.down_tile==48?wide_pair_tile:p.down_tile;
#endif
    /* Every tile is a multiple of the 16-row bucket padding, so a bucket
     * needs ceil(live_rows / tile) tasks. If P buckets are nonempty, each
     * consumes one assignment for its first task; every additional task
     * consumes at least tile more. P <= min(assignments, experts), giving
     * this exact worst-case upper bound without a device count readback. */
    const uint32_t occupied=p.assignments<e?p.assignments:e;
    p.pair_capacity=occupied+(p.assignments-occupied)/p.pair_tile;
    p.down_capacity=occupied+(p.assignments-occupied)/p.down_tile;
    p.input_bytes=(size_t)t*h*4;p.mid_bytes=(size_t)p.assignments*f*4;
    p.output_bytes=(size_t)p.assignments*h*4;
    p.gate_bytes=(size_t)e*f*(h/256)*66;
    p.down_bytes=(size_t)e*h*(f/256)*84;
    size_t cursor=0;
    p.half_offset=reserve(&cursor,(size_t)t*h*2);
    p.scaled_offset=reserve(&cursor,(size_t)p.assignments*f*2);
    p.inverse_offset=reserve(&cursor,(size_t)p.assignments*4);
    p.bounds_offset=reserve(&cursor,(size_t)(e+1)*4);
    p.token_offset=reserve(&cursor,(size_t)p.compact_rows*4);
    p.slot_offset=reserve(&cursor,(size_t)p.compact_rows*4);
    p.pair_offset=reserve(&cursor,(size_t)p.pair_capacity*4);
    p.down_offset=reserve(&cursor,(size_t)p.down_capacity*4);
    p.scratch_bytes=(cursor+255u)&~(size_t)255u;
    *out=p;return LIE_OK;
}
