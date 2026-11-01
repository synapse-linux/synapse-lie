/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_WEIGHT_TILE_LAYOUT_H
#define LIE_QWEN_Q8_WEIGHT_TILE_LAYOUT_H
#include <stddef.h>
/* Eight original Q8_0 blocks, unchanged272 bytes:16 scale bytes followed by
 * eight32-byte code packets. No floating-point conversion or padding per full tile.
 * Includers may annotate these pure integer maps for the device compiler. */
enum { LIE_Q8_WEIGHT_TILE_BLOCKS=8, LIE_Q8_WEIGHT_TILE_BYTES=272,
       LIE_Q8_WEIGHT_TILE_SCALE_BYTES=16 };
#ifndef LIE_Q8_WEIGHT_TILE_INLINE
#define LIE_Q8_WEIGHT_TILE_INLINE static inline
#define LIE_Q8_WEIGHT_TILE_LOCAL_INLINE 1
#endif
LIE_Q8_WEIGHT_TILE_INLINE size_t lie_q8_weight_tile_scale_byte(size_t block) {
    return (block/8)*272+(block%8)*2;
}
LIE_Q8_WEIGHT_TILE_INLINE size_t lie_q8_weight_tile_code_byte(size_t block,
                                                           unsigned word) {
    return (block/8)*272+16+(block%8)*32+(size_t)word*4;
}
#ifdef LIE_Q8_WEIGHT_TILE_LOCAL_INLINE
#undef LIE_Q8_WEIGHT_TILE_LOCAL_INLINE
#undef LIE_Q8_WEIGHT_TILE_INLINE
#endif
#endif
