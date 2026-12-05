/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ROUTED_H
#define LIE_HIP_QWEN_ROUTED_H
#include "lie/qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed original representations, routes and ordered stream. No allocation
 * or completion wait; scaled calls retain the original last-error query.
 * Graph users retain all borrowed buffers through completion. */
bool lie_hip_qwen_routed(const lie_qwen_routed_request *, const lie_qwen_routed_bindings *,
                         void *stream);
/* Exact MXFP4 BN128 variant. The host owns ordinary prefill eligibility. */
bool lie_hip_qwen_q4_down_retire16(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, void *stream);
/* Initial Q4 PP2048 wide down with the same slot map for input and output. */
bool lie_hip_qwen_q4_down_padding_row(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, void *stream);
/* Lossless GGUF-to-Plane128 conversion. Both views have the original payload
 * size, exclude guard bytes and must be disjoint. Enqueue on the borrowed stream. */
bool lie_hip_qwen_mxfp4_plane128_pack(const void *raw, size_t raw_bytes,
    void *packed, size_t packed_bytes, void *stream);
/* Packed mode is explicit. Alias row 0 only when both maps are the same
 * and the caller supplies an input extent containing that row. */
bool lie_hip_qwen_q4_down_plane128(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, size_t weight_bytes, uint32_t activation_rows,
    bool padding_alias, void *stream);
bool lie_hip_qwen_routed_mixed_pair(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *, void *stream);
/* Exact Q4_K mixed-pair weight transport for the caller's first PP2048. */
bool lie_hip_qwen_q4_gate_half_wave_ds(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, void *stream);
/* Build the final PP2048 Q4 route from ten device IDs. The caller lends
 * 10 descriptors, 513 bounds, and 160 entries per row map on one stream. */
bool lie_hip_qwen_q4_build_last_route(const int32_t *last_ids,
    int32_t *tiles, int32_t *bounds, int32_t *rows_in, int32_t *rows_out,
    void *stream);
/* Select the original expert tiles containing the last PP2048 Q4 row. */
bool lie_hip_qwen_q4_select_last_route_tiles(const int32_t *mixed,
    const int32_t *bounds, const int32_t *slots, uint32_t *selected,
    unsigned tiles, void *stream);
#if defined(LIE_QWEN_Q2_CODE_REUSE_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_REUSE_DIAGNOSTIC
/* Private raw-code temporal reuse; same original borrowed Q2 bindings/stream. */
bool lie_hip_qwen_routed_code_reuse(const lie_qwen_routed_request *,
                                   const lie_qwen_routed_bindings *, void *stream);
#endif
#if defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC
/* Internal model/qualifier entry: native transport, seven live arguments. */
bool lie_hip_qwen_routed_fixed_surface(const lie_qwen_routed_request *,
                                       const lie_qwen_routed_bindings *, void *stream);
#endif
#if defined(LIE_QWEN_Q2_PAIR_LOAD_DIAGNOSTIC) && LIE_QWEN_Q2_PAIR_LOAD_DIAGNOSTIC
/* Opt-in synthetic qualifier only, borrowed bindings/stream; no model selector. */
bool lie_hip_qwen_routed_pair_load(const lie_qwen_routed_request *,
                                   const lie_qwen_routed_bindings *, void *stream);
#endif
#if defined(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC) && LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC
/* Isolated dead-fragment-store qualifier; same borrowed original Q2 bindings. */
bool lie_hip_qwen_routed_live_act(const lie_qwen_routed_request *,
                                 const lie_qwen_routed_bindings *, void *stream);
#endif
#if defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) && LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC
/* Private palette/fragment qualifier; original borrowed Q2 bindings and stream. */
bool lie_hip_qwen_routed_half_fragment(const lie_qwen_routed_request *,
                                      const lie_qwen_routed_bindings *, void *stream);
#endif
#if defined(LIE_QWEN_IQ2_HALFWAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_HALFWAVE_DIAGNOSTIC
/* Borrowed original IQ2 pair bindings/stream; no model selector or wait. */
bool lie_hip_qwen_routed_iq2_halfwave(const lie_qwen_routed_request *,
                                     const lie_qwen_routed_bindings *, void *stream);
#endif
bool lie_hip_qwen_routed_scaled_pack(const float *input, void *half_output, float *inverse,
                                     uint32_t rows, uint32_t cols, void *stream);
bool lie_hip_qwen_routed_scaled_pack_early(const float *input, void *out, float *inverse,
                                          uint32_t rows, uint32_t cols, void *stream);
bool lie_hip_qwen_routed_compact(const int32_t *ids, const uint32_t *counts, int32_t *bounds,
                                 int32_t *cursors, int32_t *rows_token, int32_t *rows_slot,
                                 uint32_t rows, uint32_t used, uint32_t experts, void *stream);
#ifdef __cplusplus
}
#endif
#endif
