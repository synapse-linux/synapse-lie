/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_F16_PROJECTION_H
#define LIE_QWEN_F16_PROJECTION_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_QWEN_F16_DENSE_Q8,LIE_QWEN_F16_DENSE_HALF,LIE_QWEN_F16_ATTENTION,
    LIE_QWEN_F16_HC_MIX_Q8,LIE_QWEN_F16_HC_MIX_RAW,LIE_QWEN_F16_HC_MIX_RAW_Q8,
    LIE_QWEN_F16_SSM
} lie_qwen_f16_projection_kind;
typedef enum {
    LIE_QWEN_F16_SHORT,LIE_QWEN_F16_NARROW,LIE_QWEN_F16_WIDE,
    LIE_QWEN_F16_HC_UP,LIE_QWEN_F16_EIGHT_ROWS,
    LIE_QWEN_F16_HALF,LIE_QWEN_F16_HALF_HC_DOWN,LIE_QWEN_F16_HALF_HC_UP,
    LIE_QWEN_F16_STACKED_QKV,LIE_QWEN_F16_MIX_Q8,LIE_QWEN_F16_MIX_RAW,
    LIE_QWEN_F16_MIX_RAW_Q8,LIE_QWEN_F16_CONV,LIE_QWEN_F16_CONV_TILE128,
    LIE_QWEN_F16_CONV_TILE64,LIE_QWEN_F16_CONV_TILE64_COMPACT,
    LIE_QWEN_F16_CONV_ASPECT,LIE_QWEN_F16_OUTPUT_TILE128,
    LIE_QWEN_F16_CONV_SLIDING,LIE_QWEN_F16_CONV_WAVE16,
    LIE_QWEN_F16_CONV_GROUP4,LIE_QWEN_F16_CONV_INPUT_LATE,
    LIE_QWEN_F16_CONV_FEATURE_REUSE,LIE_QWEN_F16_CONV_FULL_TOKENS,
    LIE_QWEN_F16_CONV_LDS_COLOUR,LIE_QWEN_F16_CONV_GRID4_FIXED
} lie_qwen_f16_projection_route;
typedef struct {
    lie_qwen_f16_projection_route route;
    uint32_t grid_x,grid_y,threads,inject_parts,inject_threads,boundary_grid_x,boundary_grid_y;
} lie_qwen_f16_projection_plan;
/* Pure selected-profile geometry. Invalid/overflowing inputs leave out intact.
 * Q8 means original Q8_0 weights, not the F16 activation/output storage. */
bool lie_qwen_f16_projection_plan_make(lie_qwen_f16_projection_kind,
    size_t rows,size_t m,size_t k,lie_qwen_f16_projection_plan *out);
/* Diagnostic output-tile alternative over the same SSM arithmetic.
 * The default planner/selector remains unchanged until GPU qualification. */
bool lie_qwen_f16_ssm_variant_plan_make(bool tile128,size_t rows,size_t m,
    size_t k,lie_qwen_f16_projection_plan *out);
/* Diagnostic schedules: original; retile and four-slice reuse; same-area
 * aspect trades weight reconstruction for token delivery; sliding keeps the
 * original GEMM and reuses the convolution window per feature. No admission. */
typedef enum {
    LIE_QWEN_SSM_ORIGINAL=0,LIE_QWEN_SSM_RETILE=1,LIE_QWEN_SSM_COMPACT=2,
    LIE_QWEN_SSM_ASPECT=3,LIE_QWEN_SSM_SLIDING=4
} lie_qwen_ssm_schedule;
bool lie_qwen_f16_ssm_schedule_plan_make(lie_qwen_ssm_schedule,
    size_t rows,size_t m,size_t k,lie_qwen_f16_projection_plan *out);
/* Diagnostic plain Q8/F16 output tile. Only n>=1024,M2560/K6144 is retiled;
 * all other valid dense shapes retain the original plan. Invalid inputs leave
 * output unchanged. No SSM convolution, precision or default-policy change. */
bool lie_qwen_f16_output_variant_plan_make(bool tile128,size_t rows,size_t m,
    size_t k,lie_qwen_f16_projection_plan *out);
/* Diagnostic same-tile SSM: sixteen waves over the original Q8/F16 WMMA,
 * eight transpose slices retired in two cohorts. No default selection. */
bool lie_qwen_f16_ssm_wave16_plan_make(size_t rows,size_t m,size_t k,
    lie_qwen_f16_projection_plan *out);
/* Diagnostic grid traversal only: groups four feature tiles before advancing
 * token stripes. Same tile, wave count, K products and convolution. */
bool lie_qwen_f16_ssm_group4_plan_make(size_t rows,size_t m,size_t k,
    lie_qwen_f16_projection_plan *out);

/* Diagnostic input-delivery lifetime only; same native tile/waves and K order.
 * No model selector or wider/alternate weight representation is introduced. */
bool lie_qwen_f16_ssm_input_late_plan_make(size_t rows,size_t m,size_t k,
    lie_qwen_f16_projection_plan *out);

/* Diagnostic useful-output reuse:512feature rows x128tokens,one K32 stage,
 * sixteen waves. Native input/weight lookahead and arithmetic are retained. */
bool lie_qwen_f16_ssm_feature_reuse_plan_make(size_t rows,size_t m,size_t k,
    lie_qwen_f16_projection_plan *out);

/* Private exact2048-token mask specialization, not a new arithmetic route.
 * Complete token tiles make input/epilogue tail predicates redundant. Generic
 * and ragged callers retain the native path; no model/default selection. */
bool lie_qwen_f16_ssm_full_tokens_plan_make(size_t rows,size_t m,size_t k,
    lie_qwen_f16_projection_plan *out);

/* Qualified original-Q8 addressing only. Accept an unchanged native SSM plan
 * and exact2048-row prefill geometry; never retile, narrow precision or mutate
 * a plan. False retains native, including every decode/tail/alternate route. */
bool lie_qwen_f16_ssm_buffer_select(const lie_qwen_f16_projection_plan *native,
    size_t rows,const void *weights,bool qualified);

#ifdef __cplusplus
}
#endif
#endif
