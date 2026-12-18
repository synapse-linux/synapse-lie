/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_MODEL_H
#define LIE_QWEN_ATTENTION_MODEL_H
#include "lie/qwen_attention_view.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared qualification envelope; it does not execute attention or select a
 * numerical variant. Ordinary sparse PP2048 only; other regimes remain native. */
typedef struct {
    uint32_t rows,start_pos,heads,kv_heads,head_dim,ratio,mask_words;
    uint32_t scratch_rows,context_capacity;
    bool sparse,last_only,ordinary_prefill;
} lie_qwen_attention_model_request;
bool lie_qwen_attention_model_prefill_plan(const lie_qwen_attention_model_request*,lie_qwen_attention_plan*);
/* The qualified F32 pair is a full 2048-row C1 prefill with a frontier
 * at or below 65536. Returns a two-head scalar launch or refuses. */
bool lie_qwen_attention_head_pair_prefill_plan(const lie_qwen_attention_model_request*,
                                              lie_qwen_attention_plan*);
/* Same admission envelope, with the three-head bitmap reader selected for
 * qualified chunks through 8192 physical tokens when enabled. */
bool lie_qwen_attention_f32_prefill_plan(const lie_qwen_attention_model_request*,
                                        bool enable_three_heads, lie_qwen_attention_plan*);
/* Only after the dense first-chunk plan succeeds. Overrides can disable
 * a qualified choice but cannot admit a new phase or weight layout. */
typedef enum {
    LIE_QWEN_QUAD_DENSE_DPP,
    LIE_QWEN_QUAD_SCORE_PREFETCH,
    LIE_QWEN_QUAD_SOFTMAX_DPP,
    LIE_QWEN_QUAD_SCATTER_AR,
    LIE_QWEN_QUAD_SCATTER_PREFETCH
} lie_qwen_quad_variant;
lie_qwen_quad_variant lie_qwen_attention_f32_quad_variant(bool automatic_mtp, bool antirez_q2,
    const char *score_prefetch, const char *softmax_dpp);
/* Replace the score reduction only. Preserve the selected load and softmax paths. */
lie_qwen_quad_variant lie_qwen_attention_f32_quad_scores(lie_qwen_quad_variant base,
    bool mtp_prefill, const char *scatter_override);
/* After dense four-head admission and score selection, only short AR
 * scatter can change key loading. Keep the explicit diagnostic API. */
lie_qwen_quad_variant lie_qwen_attention_f32_quad_key_load(lie_qwen_quad_variant scores,
    uint32_t context_capacity, const char *ar_key_prefetch);
/* The tuned default is restricted to optimized gfx1151 Antirez Q2 and Q4
 * C1 targets. It borrows the key load without invoking a predictor. */
lie_qwen_quad_variant lie_qwen_attention_f32_quad_key_select(lie_qwen_quad_variant scores,
    uint32_t context_capacity, bool halo_antirez_c1, const char *ar_key_prefetch);
/* Dense four-head plan for the short, initial 2,048-row F32 chunk. */
bool lie_qwen_attention_f32_quad_dense_plan(const lie_qwen_attention_model_request*,
                                           lie_qwen_attention_plan*);
/* Keep the explicit diagnostic entry point independent of the model default. */
bool lie_qwen_attention_f32_quad_dispatch(const lie_qwen_attention_model_request*,
    bool short_dpp, const char *release_override, lie_qwen_attention_plan*);
/* At release capacity the Halo provider selects ordinary C1 AR for Antirez
 * Q2 and Q4, plus automatic C1 MTP for Q2 only. Short DPP is independent. */
bool lie_qwen_attention_f32_quad_select(const lie_qwen_attention_model_request*,
    bool short_dpp, bool release_default, const char *release_override, lie_qwen_attention_plan*);
enum { LIE_QWEN_ATTENTION_COMPACT_BLOCKS = 512 };
/* Size of the borrowed indexer score span for a qualified sparse chunk.
 * Zero keeps the paired bitmap path. Reuse starts after the last score
 * consumer on the shared stream. */
size_t lie_qwen_attention_head_pair_compact_workspace(const lie_qwen_attention_plan*,
    uint32_t first_position, uint32_t selected_blocks, size_t available_bytes);
/* Select the ordinary C1 F32 route and its shared-stream scratch loan.
 * The paired route beyond 64K requires the complete compact workspace.
 * Zero available bytes keeps the existing bitmap/fallback behavior. */
bool lie_qwen_attention_f32_prefill_route(const lie_qwen_attention_model_request*,
    bool enable_three_heads, uint32_t selected_blocks, size_t available_bytes,
    lie_qwen_attention_plan*, size_t* compact_bytes);
/* The explicit compact option changes the group width after a complete
 * scratch loan is available. The dense and bitmap decisions are independent. */
bool lie_qwen_attention_f32_prefill_grouped_route(const lie_qwen_attention_model_request*,
    bool enable_three_heads, bool enable_compact_three_heads,
    uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan*,
    size_t* compact_bytes);
/* Explicit compact width for a qualified scratch loan. The bitmap route
 * keeps its own width selection. */
bool lie_qwen_attention_f32_prefill_compact_route(const lie_qwen_attention_model_request*,
    bool enable_three_heads, uint32_t compact_heads, uint32_t selected_blocks,
    size_t available_bytes, lie_qwen_attention_plan*, size_t* compact_bytes);
bool lie_qwen_attention_f32_prefill_compact_model_route(const lie_qwen_attention_model_request*,
    bool enable_three_heads, bool bitmap_through_32k, uint32_t compact_heads,
    uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan*, size_t* compact_bytes);
/* Diagnostic compact reader for the original three-head sparse shape at
 * the 4K, 6K and 8K frontiers, with the same ordered F32 arithmetic. */
bool lie_qwen_attention_f32_prefill_early_compact_route(const lie_qwen_attention_model_request*,
    uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan*, size_t* compact_bytes);
/* Apply only after the F32 plan has selected the sparse three-head bitmap reader. */
bool lie_qwen_attention_f32_bitmap_dpp_default(const lie_qwen_attention_model_request*);
/* Keep the 16K rule for both formats. The release-size extension is Q2 only. */
bool lie_qwen_attention_f32_bitmap_dpp_select(const lie_qwen_attention_model_request*, bool antirez_q2);
/* The wider compact route is qualified on whole chunks from 32K to 256K. */
bool lie_qwen_attention_f32_compact_four_default(uint32_t first_position);
uint32_t lie_qwen_attention_f32_compact_default_heads(uint32_t first_position, bool antirez_q2);
bool lie_qwen_attention_grouped_softmax_default(const lie_qwen_attention_model_request *request, bool antirez_q2);
bool lie_qwen_attention_mtp_f32_prefill_default(const lie_qwen_attention_model_request *request);
/* Opt-in eight-slot text engine. Admit the first Q4 dense prompt chunk
 * at the measured 16K allocation only. No draft or decode policy input. */
bool lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *request,
                                          bool antirez_q4);
/* Independent cold-owner routes at C8. The engine admits the weight
 * family once. Neither switch grants ownership or enables decode. */
bool lie_qwen_attention_c8_cold_prefill(const lie_qwen_attention_model_request *request,
                                        bool isolated, bool dense, bool sparse);
/* Original Q2 wave-local keys at the measured 256K allocation. */
bool lie_qwen_attention_q2_wave_keys_default(const lie_qwen_attention_model_request *request);
/* Original Q4 four-head finalization at the measured 256K allocation. */
bool lie_qwen_attention_q4_quad_finalize_default(const lie_qwen_attention_model_request *request);
bool lie_qwen_attention_model_view_plan(const lie_qwen_attention_model_request*,const lie_qwen_attention_view*,lie_qwen_attention_view_plan*);
#ifdef __cplusplus
}
#endif
#endif
