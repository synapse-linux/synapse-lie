/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_QWEN_MMQ_INTERNAL_H
#define LIE_GLM53_QWEN_MMQ_INTERNAL_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

/* C17 owns the bounded workspace layout. Numerical launchers receive plain
 * pointers, never an upstream context/pool. No allocation or GPU query here.
 * Dense input/output are [tokens,K]/[tokens,M]. Routed IDs are [tokens,slots],
 * output is [tokens,slots,M]; unique_inputs selects [tokens,slots,K] rather
 * than shared [tokens,K]. Scratch and maps remain alive through completion.
 * A plan refusal leaves OUT untouched. Maximum4096 tokens,288 banks/top8.
 * The tiled activation encoding is the original per-format Qwen MMQ layout,
 * distinct from vector Q8_1; stored original weights are never converted. */
typedef struct lie_glm53_mmq_plan {
    uint32_t type, columns, rows, tokens, experts, slots, unique_inputs;
    uint32_t tile_columns, assignments, input_rows, id_blocks;
    size_t input_bytes, output_bytes, weight_bytes, packed_bytes, scratch_bytes;
    size_t ids_src_offset, ids_dst_offset, bounds_offset;
    size_t ranks_offset, counts_offset;
} lie_glm53_mmq_plan;

#define LIE_GLM53_MMQ_MAX_PROJECTIONS 16u
enum { LIE_GLM53_MMQ_D4,LIE_GLM53_MMQ_DS4,LIE_GLM53_MMQ_D2S6 };
/* Maps have no dependence on K, weight type or shared/unique input geometry.
 * ids_dst is also the unique-down input row; ids_src is the shared input row.
 * One ordered preparation can serve gate/up/down with separate packed scratch. */
typedef struct lie_glm53_mmq_routes {
    uint32_t tokens,experts,slots,assignments,id_blocks;
    size_t ids_src_offset,ids_dst_offset,bounds_offset,ranks_offset,counts_offset,bytes;
} lie_glm53_mmq_routes;
lie_status lie_glm53_mmq_routes_make(uint32_t tokens,uint32_t experts,uint32_t slots,
    lie_glm53_mmq_routes *,lie_error *);
/* Canonical plans; independent outputs may be grouped by compatible original
 * tiled activation encoding. Stable first-seen family order, no allocation.
 * Caller validates all buffer aliases before any preparation or projection. */
typedef struct lie_glm53_mmq_group {
    lie_glm53_mmq_plan plan[LIE_GLM53_MMQ_MAX_PROJECTIONS];
    uint32_t count,families,order[LIE_GLM53_MMQ_MAX_PROJECTIONS];
    uint32_t layout[LIE_GLM53_MMQ_MAX_PROJECTIONS];
    size_t scratch_bytes;
} lie_glm53_mmq_group;
lie_status lie_glm53_mmq_group_make(const lie_glm53_mmq_plan *,uint32_t count,
    lie_glm53_mmq_group *,lie_error *);

lie_status lie_glm53_mmq_plan_make(uint32_t type, uint32_t columns,
    uint32_t rows, uint32_t tokens, uint32_t experts, uint32_t slots,
    uint32_t unique_inputs, uint32_t tile_columns,
    lie_glm53_mmq_plan *out, lie_error *error);
/* Prepared projection launch policy for a canonical plan. The retained
 * conventional kernel strides through every expert's actual column tiles.
 * Dense projections keep the complete grid; routed projections use at most
 * four column workgroups per row tile/bank. No distinct-ID or balance premise.
 * Standalone MMQ remains the original full-grid numerical control. */
uint32_t lie_glm53_mmq_prepared_column_grid(const lie_glm53_mmq_plan *);

/* Original Q8_0 per-head weights [H,M,K], F32 input [T,H,K] and output
 * [T,H,M]. Heads are MMQ channels, never routed expert assignments. The
 * selected quantizer's channel stride uses K padded to its 512-value grid;
 * padding inputs are zero; packed code bytes are not assumed zero. Strides
 * name their units explicitly. One final speculative-read guard, as upstream.
 * No transposition, allocation, activation cache or weight conversion. */
typedef struct lie_glm53_mmq_heads_plan {
    uint32_t type,columns,rows,heads,tokens,tile_columns,padded_columns;
    uint32_t input_token_floats,input_head_floats,weight_row_blocks,weight_head_blocks;
    uint32_t packed_head_words,output_token_floats,output_head_floats;
    size_t input_bytes,output_bytes,weight_bytes,packed_bytes,scratch_bytes;
} lie_glm53_mmq_heads_plan;
lie_status lie_glm53_mmq_heads_make(uint32_t type,uint32_t columns,uint32_t rows,
    uint32_t heads,uint32_t tokens,uint32_t tile_columns,
    lie_glm53_mmq_heads_plan *,lie_error *);
int lie_glm53_qwen_mmq_heads_launch(void *,const lie_glm53_mmq_heads_plan *,
    const void *weights,const float *input,void *scratch,float *output);

/* Launch-only, FIFO in the caller's owned stream. PLAN must be constructed by
 * the C17 planner. Map builder's copied stable three-pass kernels use caller
 * scratch; no global scratch growth. IDs produced by the owned GLM router are
 * 0..experts-1. General negative/out-of-range IDs are mapped as inactive and
 * output is cleared before projection; no unchecked weight-bank addressing.
 * No tiled epilogue, F16 persistent state, SoA weight copy or stream-K is used. */
int lie_glm53_qwen_mmq_launch(void *stream, const lie_glm53_mmq_plan *plan,
    const void *weights, const float *input, const int32_t *ids,
    void *scratch, float *output);
/* Explicit launch-only prepared operations. No opaque cache/executor or map
 * allocation. Map/scratch regions are independent and live through completion. */
int lie_glm53_qwen_mmq_routes_launch(void *,const lie_glm53_mmq_routes *,
    const int32_t *ids,void *maps);
int lie_glm53_qwen_mmq_pack_launch(void *,const lie_glm53_mmq_plan *,const float *,
    const lie_glm53_mmq_routes *,const void *maps,void *packed);
int lie_glm53_qwen_mmq_project_launch(void *,const lie_glm53_mmq_plan *,const void *weights,
    const void *packed,const lie_glm53_mmq_routes *,const void *maps,float *out);
int lie_glm53_qwen_mmq_kda_half_project_launch(void *,const lie_glm53_mmq_plan *,
    const void *weights,const void *packed,void *out);

#ifdef __cplusplus
}
#endif
#endif
