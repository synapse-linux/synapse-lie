/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_RECURRENT_H
#define LIE_QWEN_RECURRENT_H
#include "lie/qwen_launch.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed stable per-prefix GPU addresses. C++ default initialization is
 * retained for the transitional caller; C initializes with {0}. */
typedef struct lie_qwen_rollback_rows {
#ifdef __cplusplus
    float *rows[7]{};
#else
    float *rows[7];
#endif
} lie_qwen_rollback_rows;

/* The allocation owner never changes. Only the current device views and
 * the complete first rollback row may exchange roles. Later rows can be
 * compressed updates and must stay in their original slots. */
typedef struct lie_qwen_linear_state {
    float *conv_state, *state;
    lie_qwen_rollback_rows conv_snapshots, state_snapshots;
} lie_qwen_linear_state;

typedef bool (*lie_qwen_restore_copy)(void *ctx, float *to, const float *from, size_t bytes);
typedef bool (*lie_qwen_restore_wait)(void *ctx);

/* After the verifier drains, publish row zero as the live recurrent state.
 * Restore the original addresses before graph replay or freeing row zero.
 * On copy/drain failure the live pointers stay valid for retirement. */
bool lie_qwen_gdn_take_first(lie_qwen_linear_state *layers, size_t count, bool *rotated);
bool lie_qwen_gdn_restore_views(lie_qwen_linear_state *layers, size_t count, bool *rotated,
                                size_t state_bytes, size_t conv_bytes, void *ctx,
                                lie_qwen_restore_copy copy, lie_qwen_restore_wait wait);

/* Device-accessible per-request views, matching the original batched layout.
 * Buffers/history/rollback are disjoint across requests; no ownership transfer. */
typedef struct lie_qwen_gdn_batch_item {
    const float *qkv, *z, *alpha_beta;
    float *conv_state, *conv_scratch, *qn, *kn, *raw, *state, *out;
    lie_qwen_rollback_rows state_snapshots, conv_snapshots;
    uint32_t n_tokens;
} lie_qwen_gdn_batch_item;
typedef struct {
    const float *qkv, *z, *alpha_beta, *conv_w, *a, *dt, *norm_w;
    float *conv_state, *conv_scratch, *qn, *kn, *raw, *state, *out;
    void *out_q8, *out_half;
    lie_qwen_rollback_rows state_snapshots, conv_snapshots;
    uint32_t qkv_stride, z_stride;
    float eps;
} lie_qwen_gdn_bindings;
typedef struct {
    const float *conv_w, *a, *dt, *norm_w;
    uint32_t qkv_stride, z_stride, k_heads, v_heads;
    float eps;
} lie_qwen_gdn_batch_parameters;
/* Host-only GDN choices. matrix_rows is the existing prefill-phase predicate;
 * the caller still probes its established F16 dense route and owns all HIP
 * calls, borrowed buffers, snapshots, errors and fallback. */
typedef struct {
    bool has_ssm_in, projections_ready, speculative, matrix_rows;
    uint32_t rows, max_batch, output_storage_type, output_rows, output_cols;
    bool project_output;
} lie_qwen_gdn_host_request;
typedef enum {
    LIE_QWEN_GDN_OUTPUT_SKIP,
    LIE_QWEN_GDN_OUTPUT_HALF,
    LIE_QWEN_GDN_OUTPUT_Q8,
    LIE_QWEN_GDN_OUTPUT_DENSE
} lie_qwen_gdn_output_kind;
typedef struct {
    bool probe_convolved_f16, tiled, half_output, row_split;
    lie_qwen_gdn_output_kind output;
} lie_qwen_gdn_host_route;
lie_qwen_gdn_host_route lie_qwen_gdn_host_route_make(
    lie_qwen_gdn_host_request request);
typedef enum {
    LIE_QWEN_RECURRENT_PLE_GATE,
    LIE_QWEN_RECURRENT_PLE_CONV,
    LIE_QWEN_RECURRENT_PLE_INJECT,
    LIE_QWEN_RECURRENT_SNAPSHOT,
    LIE_QWEN_RECURRENT_HISTORY_SHIFT,
    LIE_QWEN_RECURRENT_COPY,
    LIE_QWEN_RECURRENT_CONV4_SAVED,
    LIE_QWEN_RECURRENT_CONV4,
    LIE_QWEN_RECURRENT_CONV,
    LIE_QWEN_RECURRENT_PREP_KQ,
    LIE_QWEN_RECURRENT_PREP_AB,
    LIE_QWEN_RECURRENT_ROW_SPLIT,
    LIE_QWEN_RECURRENT_PREP,
    LIE_QWEN_RECURRENT_GDN,
    LIE_QWEN_RECURRENT_EPILOGUE,
    LIE_QWEN_RECURRENT_RESTORE,
    LIE_QWEN_RECURRENT_FUSED_HALF,
    LIE_QWEN_RECURRENT_PREFILL_FUSED_HALF,
    LIE_QWEN_RECURRENT_GDN_LOCAL_QK_C1
} lie_qwen_recurrent_operation;
typedef struct {
    lie_qwen_recurrent_operation operation;
    lie_qwen_launch_grid grid;
} lie_qwen_recurrent_step;
enum { LIE_QWEN_RECURRENT_MAX_STEPS = 8 };
typedef struct {
    lie_qwen_recurrent_step steps[LIE_QWEN_RECURRENT_MAX_STEPS];
    uint32_t step_count, channels, history;
    size_t elements, history_elements;
    bool batch;
    uint32_t delivery_window; /* 0 outside row-split; otherwise 4 or 8 tokens. */
} lie_qwen_recurrent_plan;
/* Existing fixed128-wide GDN and PLE launch sequencing only. Invalid extents,
 * incomplete snapshot capacity or unsupported shapes leave out unchanged.
 * No allocation, device access, arithmetic/reduction policy or stream drain. */
bool lie_qwen_ple_gate_plan(uint32_t rows, uint32_t hidden, uint32_t streams,
                            lie_qwen_recurrent_plan *out);
bool lie_qwen_ple_conv_plan(uint32_t rows, uint32_t channels, uint32_t kernel, uint32_t dilation,
                            bool snapshots, lie_qwen_recurrent_plan *out);
bool lie_qwen_ple_inject_plan(size_t count, lie_qwen_recurrent_plan *out);
bool lie_qwen_gdn_plan(uint32_t rows, uint32_t k_heads, uint32_t v_heads, uint32_t dim,
                       uint32_t kernel, bool row_split, bool convolved, bool state_snapshots,
                       bool conv_snapshots, lie_qwen_recurrent_plan *out);
/* Ordinary one-row SSM projection already publishes convolved QKV and commits
 * all history planes. The recurrence must consume them exactly once. */
bool lie_qwen_gdn_projected_c1_plan(bool state_snapshots, bool conv_snapshots,
                                    lie_qwen_recurrent_plan *out);
bool lie_qwen_gdn_projected_c1_local_qk_plan(bool state_snapshots, bool conv_snapshots,
                                             lie_qwen_recurrent_plan *out);
/* Diagnostic delivery override. Eight-token staging is prefill-row-split only;
 * scalar/speculative/snapshot routes retain the original four-token fallback.
 * Invalid window values fail without changing out. No arithmetic policy change. */
bool lie_qwen_gdn_delivery_plan(uint32_t rows, uint32_t k_heads, uint32_t v_heads,
    uint32_t dim, uint32_t kernel, bool row_split, bool convolved,
    bool state_snapshots, bool conv_snapshots, uint32_t requested_window,
    lie_qwen_recurrent_plan *out);
/* Diagnostic full-head half-output prefill plan. The original recurrence,
 * history and preparation remain; one512-thread block owns128 state rows and
 * publishes normalized half output through two four-row LDS slots. Unsupported
 * regimes/output formats/snapshots refuse without changing out. */
bool lie_qwen_gdn_fused_half_plan(uint32_t rows,uint32_t k_heads,uint32_t v_heads,
    uint32_t dim,uint32_t kernel,bool row_split,bool convolved,
    bool state_snapshots,bool conv_snapshots,bool half_output,
    lie_qwen_recurrent_plan *out);
/* Gufo prefill fusion uses the same history shift and F16 consumer. */
bool lie_qwen_gdn_prefill_fused_plan(uint32_t rows, uint32_t k_heads,
    uint32_t v_heads, uint32_t dim, uint32_t kernel, bool row_split,
    bool convolved, bool state_snapshots, bool conv_snapshots,
    bool half_output, lie_qwen_recurrent_plan *out);
/* Exact Panel16 boundary consumer reads old history before publishing it. */
bool lie_qwen_gdn_prefill_boundary_plan(bool row_split, bool state_snapshots,
    bool conv_snapshots, bool half_output, lie_qwen_recurrent_plan *out);
bool lie_qwen_gdn_batch_plan(uint32_t count, uint32_t max_tokens, uint32_t k_heads,
                             uint32_t v_heads, lie_qwen_recurrent_plan *out);
bool lie_qwen_gdn_restore_plan(uint32_t keep, uint32_t k_heads, uint32_t v_heads,
                               lie_qwen_recurrent_plan *out);
/* Host validation examines only descriptor pointers/strides, never GPU data. */
bool lie_qwen_rollback_rows_valid(lie_qwen_rollback_rows snapshots, uint32_t rows);
bool lie_qwen_gdn_bindings_valid(const lie_qwen_gdn_bindings *bindings, uint32_t rows,
                                 uint32_t channels, uint32_t v_heads);
bool lie_qwen_gdn_batch_parameters_valid(const lie_qwen_gdn_batch_parameters *parameters,
                                         uint32_t count, uint32_t active, uint32_t channels);
size_t lie_qwen_gdn_rollback_floats(uint32_t row, uint32_t k_heads, uint32_t v_heads, uint32_t dim);
#ifdef __cplusplus
}
#endif
#endif
