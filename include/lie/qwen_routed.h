/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROUTED_H
#define LIE_QWEN_ROUTED_H
#include "lie/qwen_launch.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Operations describe original operand/storage representations, not new
 * quantization or tuning. Source storage IDs are canonical GGUF IDs. */
typedef enum {
    LIE_QWEN_ROUTED_IQ2_PAIR,
    LIE_QWEN_ROUTED_Q2,
    LIE_QWEN_ROUTED_Q2_SCALED,
    LIE_QWEN_ROUTED_Q2_SCALED_HALF,
    LIE_QWEN_ROUTED_F16,
    LIE_QWEN_ROUTED_F16_PAIR,
    /* Diagnostic same-output Q2 prefill stage depth; original remains default. */
    LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4,
    /* Diagnostic exact-shape wave-owned operand delivery, default unchanged. */
    LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE,
    /* Diagnostic only: exact Q2 down shape, qualified target required. */
    LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS,
    LIE_QWEN_ROUTED_F16_WIDE_DOWN,
    LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN,
    LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN
} lie_qwen_routed_operation;
typedef struct {
    lie_qwen_routed_operation operation;
    uint32_t storage_type, tile_rows, tiles;
    size_t m, k;
    bool packed;
} lie_qwen_routed_request;
typedef struct {
    lie_qwen_launch_grid grid;
    uint32_t tile_rows;
    bool fixed_iq2_bounds, last_error_query;
} lie_qwen_routed_plan;
typedef struct {
    const void *weights, *up, *input;
    const float *inverse, *swiglu_gate;
    const int32_t *tiles, *bounds, *rows_in, *rows_out;
    void *output;
    void *output_half;
} lie_qwen_routed_bindings;
typedef struct {
    lie_qwen_launch_grid bounds_grid, scatter_grid;
    size_t slots, rows, bytes;
} lie_qwen_routed_compact_plan;
/* Refusal leaves output unchanged. No device data access or allocation.
 * Gated F16 retains the original64/128-only tile selection.
 * Wide down is K640/M2560. It uses F16 activations. Q5_1/Q8_0 stores F16
 * at BN128. MXFP4 stores F32 at BN64 or BN128. */
bool lie_qwen_routed_plan_make(const lie_qwen_routed_request *, lie_qwen_routed_plan *);
/* Mixed Q4_K gate/up uses one grid for the validated 64/128 descriptor list. */
bool lie_qwen_routed_mixed_pair_plan_make(const lie_qwen_routed_request *, lie_qwen_routed_plan *);
/* Common exact-down shape gate; no numerical/phase selector or default change. */
bool lie_qwen_routed_q2_down_diagnostic_eligible(const lie_qwen_routed_request *);
/* Internal model qualification: exact ordinary non-MTP2048-row prefill only.
 * Caller carries session semantics; shape alone cannot identify this regime. */
/* Same fixed geometry, restricted to ordinary2048-row prefill by C17. */
bool lie_qwen_routed_fixed_surface_eligible(const lie_qwen_routed_request *,
                                            uint32_t rows, bool ordinary_prefill);
bool lie_qwen_routed_live_act_eligible(const lie_qwen_routed_request *,
                                      uint32_t rows, bool ordinary_prefill);
/* Private original-code address comparison; reuse the ordinary prefill gate. */
bool lie_qwen_routed_code_global32_eligible(const lie_qwen_routed_request *,
                                          uint32_t rows, bool ordinary_prefill);
/* Isolated original IQ2 fixed-bounds BN128 fragment-delivery qualifier only. */
bool lie_qwen_routed_iq2_halfwave_eligible(const lie_qwen_routed_request *);
/* Retained compatibility entry for the isolated paired-code qualifier. */
bool lie_qwen_routed_pair_load_eligible(const lie_qwen_routed_request *);
bool lie_qwen_routed_bindings_valid(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *);
size_t lie_qwen_routed_compact_rows(size_t slots, size_t experts);
bool lie_qwen_routed_compact_plan_make(uint32_t rows, uint32_t used, uint32_t experts,
                                       lie_qwen_routed_compact_plan *);
bool lie_qwen_routed_scaled_pack_plan(uint32_t rows, uint32_t cols, lie_qwen_launch_grid *);
#ifdef __cplusplus
}
#endif
#endif
