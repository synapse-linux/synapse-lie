/* SPDX-License-Identifier: MIT */
/* Lossless original block IDs plus four query-visibility bits. No floats. */
#ifndef LIE_HIP_QWEN_ATTENTION_QK_COMPACT_TAG_H
#define LIE_HIP_QWEN_ATTENTION_QK_COMPACT_TAG_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_QK_TAG_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_QK_TAG_INLINE static inline
#endif
/* Admitted shape: ratio4, absolute query <262144, word <2048. The incomplete
 * tail is implicit, but future selection bits must never make QK visible. */
LIE_QK_TAG_INLINE uint32_t lie_attn_qk_visible_word(uint32_t raw,uint32_t word,
        uint32_t query) {
    const uint32_t last=query/4,tail=(query+1)/4,base=word*32;
    if(base>last)return 0;
    if(base>=tail)raw=UINT32_MAX;
    else if(base+32>tail)raw|=UINT32_MAX<<(tail%32);
    if(base+31>last)raw&=UINT32_MAX>>(31-(last%32));
    return raw;
}
/* bit<32; block<65536. High16 encode metadata, never weight/KV precision. */
LIE_QK_TAG_INLINE uint32_t lie_attn_qk_tag_block(uint32_t block,uint32_t bit,
        uint32_t a,uint32_t b,uint32_t c,uint32_t d) {
    const uint32_t flags=((a>>bit)&1u)|(((b>>bit)&1u)<<1)|
        (((c>>bit)&1u)<<2)|(((d>>bit)&1u)<<3);
    return block|(flags<<16);
}
LIE_QK_TAG_INLINE uint32_t lie_attn_qk_tag_id(uint32_t tagged) {
    return tagged&65535u;
}
LIE_QK_TAG_INLINE uint32_t lie_attn_qk_tag_flags(uint32_t tagged) {
    return (tagged>>16)&15u;
}
#undef LIE_QK_TAG_INLINE
#endif
