/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VECTOR_H
#define LIE_QWEN_VECTOR_H
#include "lie/qwen_matrix.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Original Q8_1 activation blocks: F16 scale/sum plus32 signed codes.
 * This is distinct from Q8_0 weights and the tiled WMMA activation format. */
enum { LIE_QWEN_Q8_1_BLOCK_BYTES=36,LIE_QWEN_Q8_1_ROW_PADDING=512 };
typedef struct {
    uint64_t columns,padded_columns,stride_row,stride_plane,stride_group;
    uint32_t rows,planes,groups;
} lie_qwen_q8_1_view;
typedef struct {
    lie_qwen_q8_1_view view;
    size_t bytes;
    uint32_t grid_x,grid_y,grid_z,threads,fastdiv[3];
} lie_qwen_q8_1_plan;
bool lie_qwen_q8_1_plan_make(const lie_qwen_q8_1_view *,lie_qwen_q8_1_plan *);
bool lie_qwen_q8_1_contiguous(size_t rows,size_t columns,lie_qwen_q8_1_plan *);
typedef enum {LIE_QWEN_VECTOR_SINGLE,LIE_QWEN_VECTOR_BATCH,
    LIE_QWEN_VECTOR_MATRIX,LIE_QWEN_VECTOR_HC,LIE_QWEN_VECTOR_HC_GROUPED,
    LIE_QWEN_VECTOR_MATRIX_GROUPED,LIE_QWEN_VECTOR_SCATTER,
    LIE_QWEN_VECTOR_AHEAD,LIE_QWEN_VECTOR_ROW_WAVES,LIE_QWEN_VECTOR_LOOKAHEAD,
    LIE_QWEN_VECTOR_SHARED_INPUT,LIE_QWEN_VECTOR_REGISTER_ROWS,
    LIE_QWEN_VECTOR_K_COOPERATIVE} lie_qwen_vector_route;
typedef struct {
    lie_qwen_vector_route route;
    uint32_t specialization,grid_x,grid_y,threads,input_stride;
    bool ragged,gated;
} lie_qwen_vector_plan;
/* Pure existing eligibility/launch policy. Invalid/overflow leaves output
 * unchanged; no allocation, quantization, scheduling or GPU synchronization. */
bool lie_qwen_vector_plan_make(size_t rows,size_t m,size_t k,bool gated,lie_qwen_vector_plan *);
/* Target-only SSM/attention output projection. Original Q8_0 and Q8_1
 * layout. The guarded batch caller owns speculation and device admission. */
bool lie_qwen_vector_target_output_plan_make(const lie_qwen_dense_request *,
    lie_qwen_vector_plan *);
/* Gufo a38917ab cache-invariant batch profile. Explicit opt-in caller;
 * the original entry point retains its eligibility and launch geometry. */
bool lie_qwen_vector_cache_plan_make(size_t rows,size_t m,size_t k,bool gated,lie_qwen_vector_plan *);
/* Native candidate adds donor scatter/ahead leaves; legacy/cache APIs unchanged. */
bool lie_qwen_vector_native_plan_make(size_t rows,size_t m,size_t k,bool gated,lie_qwen_vector_plan *);
/* Diagnostic geometry only: original Q8_0 one-row AR SSM/attention inputs.
 * Explicit phase binding excludes prefill tails and all multi-row regimes.
 * Unsupported phase/shape/wave count leaves output unchanged. */
bool lie_qwen_vector_row_waves_plan_make(const lie_qwen_dense_request *,
    uint32_t waves,lie_qwen_vector_plan *);
/* Selected encoded-load lookahead for the qualified singleton Q8 input
 * envelope. Shape/phase eligibility and generic fallback remain C17-owned.
 * An explicit diagnostic override can request0/2/10; only absence selects
 * the default. No arithmetic, weight representation or MTP controller change. */
#define LIE_QWEN_VECTOR_DEFAULT_LOOKAHEAD 10u
bool lie_qwen_vector_lookahead_plan_make(const lie_qwen_dense_request *,
    uint32_t steps,lie_qwen_vector_plan *);
/* Diagnostic8-row AR group: false keeps global input, true stages its exact
 * 2880 original Q8_1 bytes once. Both keep the same shape/phase admission. */
bool lie_qwen_vector_shared_input_plan_make(const lie_qwen_dense_request *,
    bool shared,lie_qwen_vector_plan *);
/* Diagnostic2/4 independent output rows within one wave. Same native AR
 * envelope and per-row reduction, raw input reused in registers, no LDS. */
bool lie_qwen_vector_register_rows_plan_make(const lie_qwen_dense_request *,
    uint32_t output_rows,lie_qwen_vector_plan *);
/* Diagnostic two-wave product transport along K. Wave zero retains the
 * original ten FMA updates per lane and32-lane reduction. AR K2560 only. */
bool lie_qwen_vector_k_cooperative_plan_make(const lie_qwen_dense_request *,
    lie_qwen_vector_plan *);
/* The shared executor supplies explicit ordinary, non-MTP session semantics;
 * numerical row count alone cannot distinguish an MTP one-row fallback. */
bool lie_qwen_vector_k_cooperative_eligible(const lie_qwen_dense_request *,
    bool ordinary_decode);
#ifdef __cplusplus
}
#endif
#endif
