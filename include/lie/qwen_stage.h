/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_STAGE_H
#define LIE_QWEN_STAGE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Existing Q8 WMMA activation layout, distinct from GGUF block_q8_0 weights.
 * 16 token lanes: two 256-byte code fragments followed by 16 F32 scales.
 * Buffers retain the original 128-token macro padding. */
enum { LIE_QWEN_Q8_TILE_TOKENS=16, LIE_QWEN_Q8_TILE_BYTES=576,
       LIE_QWEN_Q8_SCALE_OFFSET=512, LIE_QWEN_Q8_MACRO_TOKENS=128 };
typedef struct {
    size_t bytes;
    uint32_t quant_blocks, swiglu_blocks;
    bool vector4;
} lie_qwen_q8_stage_plan;
/* Pure C17 shape/layout policy. Valid shapes preserve the existing threshold,
 * byte count and launch geometry. k is positive and divisible by32; zero rows
 * describes an empty allocation, never a GPU launch. Invalid/overflow refuses
 * without modifying the destination. No allocation, conversion or GPU work. */
bool lie_qwen_q8_stage_plan_make(size_t rows,size_t k,lie_qwen_q8_stage_plan *out);

/* Owner-thread scratch identities; pointers are compared, never dereferenced.
 * The transitional executor retains the arena/container lifetime. C17 owns all
 * hit/publish/invalidate and Q8 slot transitions. Producers invalidate before
 * overwriting an arena and publish only after their successful enqueue path.
 * Graph replay keeps the captured two-slot alternation. No epochs, locks,
 * callbacks, allocations or synchronization are introduced. */
typedef enum { LIE_QWEN_STAGE_F16=0,LIE_QWEN_STAGE_BF16=1,
               LIE_QWEN_STAGE_Q8_TILED=2 } lie_qwen_stage_kind;
typedef struct {
    const float *source;
    uint32_t rows;
    size_t columns;
} lie_qwen_stage_identity;
typedef struct {
    lie_qwen_stage_identity q8_tiled,half;
    bool half_bf16;
    unsigned q8_slot;
} lie_qwen_stage_cache;
static inline bool lie_qwen_stage_match(const lie_qwen_stage_cache *c,
    lie_qwen_stage_kind kind,const float *source,uint32_t rows,size_t columns) {
    const lie_qwen_stage_identity *entry;
    if(kind==LIE_QWEN_STAGE_Q8_TILED)entry=&c->q8_tiled;
    else if(kind==LIE_QWEN_STAGE_F16||kind==LIE_QWEN_STAGE_BF16){
        if(c->half_bf16!=(kind==LIE_QWEN_STAGE_BF16))return false;
        entry=&c->half;
    }else return false;
    return entry->source==source&&entry->rows==rows&&entry->columns==columns;
}
static inline void lie_qwen_stage_publish(lie_qwen_stage_cache *c,
    lie_qwen_stage_kind kind,const float *source,uint32_t rows,size_t columns) {
    lie_qwen_stage_identity *entry;
    if(kind==LIE_QWEN_STAGE_Q8_TILED)entry=&c->q8_tiled;
    else if(kind==LIE_QWEN_STAGE_F16||kind==LIE_QWEN_STAGE_BF16){
        c->half_bf16=kind==LIE_QWEN_STAGE_BF16;entry=&c->half;
    }else return;
    entry->source=source;entry->rows=rows;entry->columns=columns;
}
static inline void lie_qwen_stage_invalidate(lie_qwen_stage_cache *c,
                                            lie_qwen_stage_kind kind) {
    if(kind==LIE_QWEN_STAGE_Q8_TILED)c->q8_tiled.source=NULL;
    else if(kind==LIE_QWEN_STAGE_F16||kind==LIE_QWEN_STAGE_BF16)c->half.source=NULL;
    /* Retain dead shape/type metadata exactly as the original pointer clear. */
}
static inline unsigned lie_qwen_stage_next_q8_slot(lie_qwen_stage_cache *c) {
    const unsigned slot=c->q8_slot;c->q8_slot^=1u;return slot;
}
#ifdef __cplusplus
}
#endif
#endif
