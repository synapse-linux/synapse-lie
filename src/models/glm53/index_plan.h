/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_INDEX_PLAN_H
#define LIE_GLM53_INDEX_PLAN_H
#include "lie/executor.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GLM53_INDEX_SCORE_TILE_ROWS(context) ((context)<524288u?1024u:512u)
/* C17 causal geometry only; no model forward, allocation or GPU query.
 * Scores retain [T,max(1,context/4)]. Selection is [T,2051], in descending
 * score/lower-pool-ID order, expanded to four original tokens plus the tail.
 * Register-resident Gufo selection covers up to32768 pools; the same bounded
 * radix mechanism streams larger inputs without extra global workspace. */
enum {
    GLM_INDEX_DENSE,
    GLM_INDEX_RADIX_8192,
    GLM_INDEX_RADIX_16384,
    GLM_INDEX_RADIX_32768,
    GLM_INDEX_RADIX_STREAM
};
typedef struct lie_glm53_index_plan {
    uint32_t context,position,tokens,score_stride,first_pools,last_pools;
    uint32_t strategy,threads;
    size_t score_bytes,selected_bytes;
} lie_glm53_index_plan;
/* Index selection consumes F32 score rows and writes I32 token IDs. This is
 * a numerical buffer contract; GGUF weight types are bound separately. */
typedef enum {
    GLM_INDEX_VALUE_F32 = 1,
    GLM_INDEX_VALUE_I32 = 2
} lie_glm53_index_value_type;
typedef enum {
    GLM_INDEX_SELECTED_AUTO = 0,
    GLM_INDEX_SELECTED_REFERENCE = 1,
    GLM_INDEX_SELECTED_OVERRIDE = 2
} lie_glm53_index_selection_reason;
typedef struct lie_glm53_index_selection {
    lie_glm53_index_plan geometry;
    uint32_t score_type, output_type;
    uint32_t selected_strategy, launch_threads, reason;
    int32_t requested_strategy; /* -1 means geometry-selected AUTO. */
    bool preview;
} lie_glm53_index_selection;
/* One C17 resolver owns strategy applicability for the actual HIP launcher.
 * Preview must preserve scores for exact refinement; scalar selection can
 * serve that mode only through its non-destructive visible<=2048 branch.
 * Override may select a larger radix or the stream variant,
 * but cannot truncate the visible key rows. */
lie_status lie_glm53_index_selection_make(uint32_t context,uint32_t position,
    uint32_t tokens,bool reference,bool preview,int strategy_override,
    lie_glm53_index_selection *,lie_error *);
/* One bounded score-buffer tile within an unchanged causal batch. The C17
 * planner owns offsets and the full-batch selector strategy; HIP only binds
 * the resulting views and launches the existing numerical bodies. */
typedef struct lie_glm53_index_score_tile {
    uint32_t offset,tokens,position,score_stride,strategy,full_key_rows;
    size_t query_f32_offset,weights_f32_offset,selected_offset;
    size_t packed_query_bytes,score_bytes,selected_bytes,maximum_offset;
} lie_glm53_index_score_tile;
lie_status lie_glm53_index_plan_make(uint32_t context,uint32_t position,
    uint32_t tokens,lie_glm53_index_plan *,lie_error *);
lie_status lie_glm53_index_score_tile_make(uint32_t context,uint32_t position,
    uint32_t tokens,uint32_t offset,uint32_t tile_rows,
    lie_glm53_index_score_tile *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
