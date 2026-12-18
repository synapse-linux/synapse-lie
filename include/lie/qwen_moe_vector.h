/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MOE_VECTOR_H
#define LIE_QWEN_MOE_VECTOR_H
#include "lie/gpu_launch.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Original grouped descriptor: eight independent token rows per expert. */
typedef struct {
    int32_t expert, anchor, token[8];
    uint32_t slots[8];
} lie_qwen_moe_batch_group;
typedef struct {
    uint32_t storage_type, k, m, tokens, used, input_stride;
    /* Rows4 handles 1..8 complete ten-slot rows and the diagnostic
     * 16-position verification cohort. tokens counts flattened slots. */
    bool gated, fixed_q2_down;
} lie_qwen_moe_vector_shape;
/* Exact selected host routes for the existing expert launchers. A route does
 * not allocate scratch, access expert IDs or perform numerical work. */
typedef struct {
    uint32_t storage_type, k, m, experts;
} lie_qwen_expert_binding;
typedef struct {
    lie_qwen_expert_binding weight;
    uint32_t rows, used, tokens, expert_ff;
    bool prefill;
} lie_qwen_experts_request;
typedef enum {
    LIE_QWEN_EXPERTS_VECTOR = 0,
    LIE_QWEN_EXPERTS_FIXED_Q2_DOWN,
    LIE_QWEN_EXPERTS_TILED
} lie_qwen_experts_route;
lie_qwen_experts_route lie_qwen_experts_route_select(
    const lie_qwen_experts_request *);
/* Diagnostic MXFP4 MMQ route for the original Antirez Q4 prefill shape. */
bool lie_qwen_experts_mxfp4_mmq_candidate(const lie_qwen_experts_request *);
/* Internal opt-in route for complete4..8 target rows, each expanded to ten
 * expert slots. Reuse the already qualified scalar Rows4/Q8_1 algorithm;
 * reject prefill, other shapes/types and incomplete slot groups. This pure
 * predicate never changes the ordinary selector or allocates workspace. */
bool lie_qwen_experts_wide_down_candidate(const lie_qwen_experts_request *);
/* After the wide IQ2 gate only. Keep the two epilogues and the Q2_K dots. */
bool lie_qwen_experts_cohort_down_candidate(const lie_qwen_experts_request *);
/* Diagnostic exact-verifier router reuse. This predicate admits only the
 * original stacked F16 router shape qualified against singleton arithmetic.
 * The caller must already own an exact target row group and its scratch view;
 * shared experts and top-k retain their existing per-row execution. */
bool lie_qwen_router_rows_candidate(uint32_t storage_type, uint32_t k,
                                    uint32_t m, uint32_t rows, bool prefill);
typedef struct {
    lie_qwen_expert_binding gate, up;
    uint32_t tokens, used;
    bool prefill;
} lie_qwen_gated_experts_request;
typedef enum {
    LIE_QWEN_GATED_EXPERTS_GENERIC = 0,
    LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR,
    LIE_QWEN_GATED_EXPERTS_VECTOR_PAIR,
    LIE_QWEN_GATED_EXPERTS_IQ2_PAIR,
    LIE_QWEN_GATED_EXPERTS_Q4_PAIR
} lie_qwen_gated_experts_route;
lie_qwen_gated_experts_route lie_qwen_gated_experts_route_select(
    const lie_qwen_gated_experts_request *);
/* One original Antirez AR C1 input can feed both exact gated vector paths. */
bool lie_qwen_moe_input_reuse_eligible(const lie_qwen_gated_experts_request *);
bool lie_qwen_moe_input_reuse_default(uint32_t position, bool antirez_q2);
uint64_t lie_qwen_moe_input_reuse_graph_key(uint64_t trunk, bool enabled);
/* Internal candidate: actual target IQ2 envelope, outside prefill. */
bool lie_qwen_iq2_fragment_candidate(const lie_qwen_gated_experts_request *);
/* MoeExperts selection is split at RouteHints: admission is read before its
 * possible failure, while tile and epilogue choices use the resulting map. */
typedef struct {
    lie_qwen_expert_binding gate, up, down;
    uint32_t tokens, used, hidden_size, expert_ff, hc_count, hc_low_rank;
    bool prefill, wide_mixer, output_is_block;
} lie_qwen_moe_host_request;
/* Exact raw Q4_K gate/up and raw MXFP4 down triplet. */
bool lie_qwen_moe_q4_gate_pack_eligible(const lie_qwen_moe_host_request *,
    bool ordinary_decode, size_t packed_capacity);
bool lie_qwen_moe_q4_gate_pack_default(uint32_t position);
uint64_t lie_qwen_routed_gate_pack_graph_key(uint64_t trunk, bool enabled);
typedef struct {
    bool iq2_wmma, compact_down;
} lie_qwen_moe_host_admission;
typedef enum {
    LIE_QWEN_MOE_EPILOGUE_SCALAR = 0,
    LIE_QWEN_MOE_EPILOGUE_VEC4,
    LIE_QWEN_MOE_EPILOGUE_F16,
    LIE_QWEN_MOE_EPILOGUE_F32_PENDING
} lie_qwen_moe_epilogue_route;
typedef struct {
    bool wmma_experts, pair_map, wide_down, generic_q2_down;
    lie_qwen_moe_epilogue_route epilogue;
} lie_qwen_moe_host_dispatch;
lie_qwen_moe_host_admission lie_qwen_moe_host_admit(
    const lie_qwen_moe_host_request *);
lie_qwen_moe_host_dispatch lie_qwen_moe_host_dispatch_select(
    const lie_qwen_moe_host_request *, lie_qwen_moe_host_admission,
    uint32_t tile_rows, uint32_t tiles64, uint32_t down_tiles);
/* Allow a controlled down-only comparison when the block already uses the
 * paired gate/up map at BN128. Decode and MXFP4 keep their original routes. */
bool lie_qwen_moe_q4_wide_down_eligible(const lie_qwen_moe_host_request *,
    lie_qwen_moe_host_dispatch, uint32_t pair_rows, uint32_t pair_tiles);
/* Opt-in Antirez Q4 prefill with the existing paired map and F32 epilogue. */
bool lie_qwen_moe_mxfp4_wide_down_eligible(const lie_qwen_moe_host_request *,
    lie_qwen_moe_host_dispatch, uint32_t pair_rows, uint32_t pair_tiles);
/* Reuse the per-expert wide and tail tiles for the exact original Q4 prefill. */
bool lie_qwen_moe_mxfp4_mixed_prefill_eligible(const lie_qwen_moe_host_request *);
typedef struct {
    const char *defer_residual, *wide_down, *mixed_tiles, *wide_pair, *fused_gdn;
} lie_qwen_q4_prefill_overrides;
typedef struct {
    bool defer_residual, wide_down, mixed_tiles, wide_pair, fused_gdn;
} lie_qwen_q4_prefill_plan;
/* Explicit legacy profiles retain independent controls. An automatic profile
 * groups the verified choices and never fills in a partly overridden one. */
lie_qwen_q4_prefill_plan lie_qwen_q4_prefill_plan_resolve(bool recovered_default,
    const lie_qwen_q4_prefill_overrides *);
/* C1 text and original Q4/MXFP4 admission is supplied by the backend. */
bool lie_qwen_q4_prefill_qualified_chunk(uint32_t prefix_tokens,
    uint32_t chunk_tokens, uint32_t context_capacity);
/* The experimental 20K range applies only to ordinary prompt chunks.
 * The decode planner and speculative verifier never consume this switch. */
bool lie_qwen_q4_prefill_chunk_selected(uint32_t prefix_tokens,
    uint32_t chunk_tokens, uint32_t context_capacity, bool extended);
/* Ordinary expert-major Q4 prefill is qualified through 128K. The diagnostic
 * can retain the 8K control or exercise the full 256K range. */
uint32_t lie_qwen_moe_q4_mixed_gate_limit(const char *override);
bool lie_qwen_moe_q4_mixed_gate_prefix(uint32_t prefix_tokens, uint32_t chunk_tokens,
    uint32_t context_capacity, bool continued, uint32_t frontier_limit);
typedef enum {
    LIE_QWEN_MOE_VECTOR,
    LIE_QWEN_MOE_GROUP_SLOTS,
    LIE_QWEN_MOE_GROUP_BATCH,
    LIE_QWEN_MOE_GROUPED,
    LIE_QWEN_MOE_GROUPED_SINGLE,
    LIE_QWEN_MOE_BATCH_WAVE64,
    LIE_QWEN_MOE_BATCH_SINGLE_WAVE64,
    LIE_QWEN_MOE_FIXED_Q2_DOWN,
    LIE_QWEN_MOE_IQ2_FRAGMENT,
    LIE_QWEN_MOE_BATCH_ALL_WAVE64
} lie_qwen_moe_vector_operation;
typedef struct {
    lie_qwen_moe_vector_operation operation;
    lie_gpu_launch_grid grid;
    uint32_t block_x, block_y;
} lie_qwen_moe_vector_step;
typedef struct {
    lie_qwen_moe_vector_step steps[3];
    uint32_t count, row_group, row_stride, output_stride, expert_stride;
    size_t group_bytes;
    bool wave64;
} lie_qwen_moe_vector_plan;
/* Antirez Q4 experimental PP2048 down projection. The 20,480 rows
 * are flattened prefill slots. Partition only output rows within a wave. */
bool lie_qwen_moe_mxfp4_prefill_rows4_plan_make(const lie_qwen_moe_vector_shape *,
                                               lie_qwen_moe_vector_plan *);
/* Raw MXFP4 down for qualified wide Q4 verification cohorts.
 * The caller supplies ten flattened slots per target row. */
bool lie_qwen_moe_mxfp4_decode_rows4_plan_make(const lie_qwen_moe_vector_shape *,
                                              lie_qwen_moe_vector_plan *);
/* Lossless K64 planes of 128 rows for the original Antirez MXFP4 down
 * tensor. The caller supplies the byte extent excluding its guard tail. */
enum {
    LIE_QWEN_MXFP4_PLANE_ROWS = 128,
    LIE_QWEN_MXFP4_DOWN_M = 2560,
    LIE_QWEN_MXFP4_DOWN_K = 640,
    LIE_QWEN_MXFP4_DOWN_EXPERTS = 512,
    LIE_QWEN_MXFP4_DOWN_BYTES = 445644800
};
bool lie_qwen_moe_mxfp4_plane128_plan_make(const lie_qwen_moe_vector_shape *,
    uint32_t experts, size_t weight_bytes, lie_qwen_moe_vector_plan *);

/* Host metadata only; original formats, grouped/split and wave selection.
 * Device IDs and borrowed buffer extents remain the admitted caller contract.
 * Refusal leaves plan unchanged; there is no allocation or GPU readback. */
bool lie_qwen_moe_vector_plan_make(const lie_qwen_moe_vector_shape *, lie_qwen_moe_vector_plan *);
/* Diagnostic only. The caller must establish gfx1151 and an MTP target
 * before requesting one pass over the full Q4_K expert list. */
bool lie_qwen_moe_q4_gate_one_plan_make(const lie_qwen_moe_vector_shape *, uint32_t experts,
                                       lie_qwen_moe_vector_plan *);
/* Same grouping, workspace and output slots; refusal leaves plan unchanged. */
bool lie_qwen_moe_iq2_fragment_plan_make(const lie_qwen_moe_vector_shape *,
                                          lie_qwen_moe_vector_plan *);
bool lie_qwen_moe_batch_wave64_plan_make(uint32_t k, uint32_t rows, uint32_t used,
                                         uint32_t input_stride, lie_qwen_moe_vector_plan *);
typedef struct {
    size_t q8_bytes, group_bytes, total_bytes;
    uint32_t padded_k;
} lie_qwen_moe_scratch_plan;
bool lie_qwen_moe_scratch_plan_make(uint32_t storage, uint32_t k, uint32_t input_k, uint32_t tokens,
                                    uint32_t experts, uint32_t used, bool gated,
                                    lie_qwen_moe_scratch_plan *);
typedef struct {
    lie_qwen_moe_scratch_plan scratch;
    lie_gpu_launch_grid grouping, gate;
} lie_qwen_iq2_cohort_plan;
/* Exact Antirez Q2 verification gate/up for 9–24 target rows. */
bool lie_qwen_moe_iq2_cohort_plan_make(const lie_qwen_gated_experts_request *,
                                     lie_qwen_iq2_cohort_plan *);
#ifdef __cplusplus
}
#endif
#endif
