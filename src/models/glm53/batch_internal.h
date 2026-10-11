/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_BATCH_INTERNAL_H
#define LIE_GLM53_BATCH_INTERNAL_H
#include "qwen_mmq_internal.h"
/* The opt-in Kyojin composition also tiles at 128K to test whether halving
 * the score buffer offsets the extra per-tile index launches. */
#define LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT 131072u
#ifndef LIE_GLM53_BATCH_FLAT_HC2_ALIAS
#define LIE_GLM53_BATCH_FLAT_HC2_ALIAS 0
#endif
#ifndef LIE_GLM53_BATCH_STAGE_REUSE
#define LIE_GLM53_BATCH_STAGE_REUSE 0
#endif
#define LIE_GLM53_BATCH_STAGE_REUSE_MIN_CONTEXT 131072u
#define LIE_GLM53_DSA_VERIFY_SPLITS 12u
#define LIE_GLM53_MAX_BATCH_TOKENS 4096u
/* One causal suffix, not independent request rows. C17 owns every allocation;
 * no descriptors or device allocations are created while executing layers. */
enum {
    GB_HC0,GB_HC1,GB_HC2,GB_FLAT,GB_MIX,GB_SPLIT,GB_COLLAPSED,GB_NORM,
    GB_ATTN,GB_FFN,GB_Q,GB_K,GB_V,GB_GATE,GB_BETA,GB_OUT_GATE,GB_KDA_OUT,
    GB_LOWRANK,GB_Q_RANK,GB_Q_NORM,GB_DSA_Q,GB_KV,GB_KV_NORM,GB_Q_LOW,
    GB_ATTENDED,GB_HEADS,GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS,
    GB_SCORES,GB_SELECTED,GB_FF_GATE,GB_FF_UP,GB_FF_MID,GB_SHARED,GB_EXPERT,
    GB_ROUTE_LOGITS,GB_ROUTE_IDS,GB_ROUTE_WEIGHTS,GB_TOKENS,GB_FAULT,GB_SCRATCH,GB_MAPS,
    GB_BUFFERS
};
/* GB_HC0/GB_HC2 exchange roles after every layer. Keep the temporary flat
 * prefill plane attached to the current HC2 destination when storage is shared. */
static inline void lie_glm53_batch_bind_flat(void **buffers) {
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
    if(buffers)buffers[GB_FLAT]=buffers[GB_HC2];
#else
    (void)buffers;
#endif
}
/* The FFN intermediates are written after DSA attention. HC1 remains live
 * across the fused HC apply, so scores must keep their own allocation. */
static inline int lie_glm53_batch_stage_backing(unsigned index,uint32_t context) {
#if LIE_GLM53_BATCH_STAGE_REUSE
    if(context>=LIE_GLM53_BATCH_STAGE_REUSE_MIN_CONTEXT) {
        switch(index) {
        case GB_Q_LOW: return GB_FF_GATE;
        case GB_ATTENDED: return GB_FF_UP;
        case GB_DSA_Q: return GB_FF_MID;
        default: break;
        }
    }
#else
    (void)context;
#endif
    return (int)index;
}
static inline void lie_glm53_batch_bind_stage_reuse(void **buffers,uint32_t context) {
#if LIE_GLM53_BATCH_STAGE_REUSE
    if(buffers && context>=LIE_GLM53_BATCH_STAGE_REUSE_MIN_CONTEXT) {
        buffers[GB_Q_LOW]=buffers[GB_FF_GATE];
        buffers[GB_ATTENDED]=buffers[GB_FF_UP];
        buffers[GB_DSA_Q]=buffers[GB_FF_MID];
    }
#else
    (void)buffers;
    (void)context;
#endif
}
typedef struct lie_glm53_batch_plan {
    uint32_t tokens,context;
    size_t bytes[GB_BUFFERS],total_bytes;
} lie_glm53_batch_plan;
lie_status lie_glm53_batch_plan_make(uint32_t context,uint32_t tokens,
    lie_glm53_batch_plan *,lie_error *);
/* Plan the scratch capacity for one configured prefill call, capped only when
 * the request context itself is shorter than the requested chunk. */
lie_status lie_glm53_batch_plan_make_for_prefill(uint32_t context,
    uint32_t prefill_chunk,lie_glm53_batch_plan *,lie_error *);
#endif
