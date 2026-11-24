/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_WORD_H
#define LIE_QWEN_INDEXER_WORD_H

#include <stdint.h>

/* Shared integer publication primitive for the private numerical qualifier.
 * `above` and `tied` describe one ordered32-key word. Keep the lowest-index
 * `keep` ties, with no shift by32, narrowing, floating arithmetic or rank
 * approximation. Production selection is unchanged until GPU qualification.
 * A HIP numerical port may supply a device inline qualifier for this body. */
#ifndef LIE_QWEN_INDEXER_WORD_INLINE
#define LIE_QWEN_INDEXER_WORD_INLINE static inline
#define LIE_QWEN_INDEXER_WORD_LOCAL_INLINE 1
#endif

LIE_QWEN_INDEXER_WORD_INLINE uint32_t lie_qwen_indexer_word_select(
    uint32_t above, uint32_t tied, uint32_t keep) {
    if (keep >= 32u) return above | tied;
    uint32_t selected = 0;
    while (keep && tied) {
        const uint32_t low = tied & (0u-tied);
        selected |= low;
        tied &= tied-1u;
        --keep;
    }
    return above | selected;
}

#ifdef LIE_QWEN_INDEXER_WORD_LOCAL_INLINE
#undef LIE_QWEN_INDEXER_WORD_LOCAL_INLINE
#undef LIE_QWEN_INDEXER_WORD_INLINE
#endif
#endif
