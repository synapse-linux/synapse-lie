/* SPDX-License-Identifier: MIT */
/* Integer-only visibility for the existing four-query/16-key sparse attention.
 * No tensor arithmetic or model policy; private qualification only. */
#ifndef LIE_HIP_QWEN_ATTENTION_QK_TILE_VISIBILITY_H
#define LIE_HIP_QWEN_ATTENTION_QK_TILE_VISIBILITY_H
#include <stdbool.h>
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_ATTN_QK_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_ATTN_QK_INLINE static inline
#endif
/* A selected four-token block contributes a visible key iff its first key is
 * causal and either its selection bit is set or it is the incomplete tail.
 * Invalid/padded blocks are rejected by the causal comparison. The caller
 * passes only a live row, its immutable mask span, and up to four gathered
 * blocks in their original order. UINT32_MAX has no representable next-key
 * position and is outside the original attention launch contract. */
LIE_ATTN_QK_INLINE bool lie_attn_qk_query_tile_live(const uint32_t blocks[4],
        uint32_t count,uint32_t absolute_query,const uint32_t *words,
        uint32_t mask_words) {
    if(!blocks||!words||count>4||absolute_query==UINT32_MAX)return false;
    const uint32_t last_block=absolute_query/4;
    const uint32_t tail_block=(absolute_query+1)/4;
    /* Keep the four gathered block values in their native registers. A
     * count-bounded addressable loop materializes the Tile in private memory
     * on gfx1151; this fixed unroll has identical integer semantics. */
#if defined(__HIPCC__)
#pragma unroll
#endif
    for(uint32_t i=0;i<4;++i) {
        if(i>=count)continue;
        const uint32_t block=blocks[i];
        if(block>last_block)continue;
        if(block>=tail_block)return true;
        const uint32_t word=block/32;
        if(word<mask_words && ((words[word]>>(block%32))&1u))return true;
    }
    return false;
}
#undef LIE_ATTN_QK_INLINE
#endif
