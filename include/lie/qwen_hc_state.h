/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_STATE_H
#define LIE_QWEN_HC_STATE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Identity only: borrowed GPU buffers on the executor's existing ordered
 * stream. Publication does not transfer allocation ownership or synchronize.
 * Consumers retain a snapshot until BOTH down and up/inject have enqueued. */
typedef struct {
    const float *residual;
    const float *gamma;
    float *scales;
    uint32_t rows;
} lie_qwen_hc_norm_state;
typedef struct {
    bool moe_pending;
    bool moe_q2_half_pending;
    bool moe_f32_pending;
    bool shared_half_ready;
    bool xn_half;
    lie_qwen_hc_norm_state deferred;
    uint32_t inject_parts;
} lie_qwen_hc_state;
#define LIE_QWEN_HC_STATE_INITIALIZER {false,false,false,false,false,{NULL,NULL,NULL,0},1}
/* The caller chooses the next layer/head norm and owns its borrowed pointer.
 * Apply invalidation only after steering and observation have succeeded. */
typedef struct {
    const float *combine_gamma;
    bool invalidate_stages;
    bool normed;
} lie_qwen_hc_next_norm_route;
lie_qwen_hc_next_norm_route lie_qwen_hc_next_norm_route_make(
    const float *next_norm, bool steering_ffn);
bool lie_qwen_hc_norm_rows(uint32_t rows);
void lie_qwen_hc_norm_clear(lie_qwen_hc_norm_state *state);
bool lie_qwen_hc_norm_publish(lie_qwen_hc_norm_state *state,
    const float *residual,const float *gamma,float *scales,uint32_t rows);
bool lie_qwen_hc_norm_matches(const lie_qwen_hc_norm_state *state,
    const float *residual,const float *gamma,uint32_t rows);
/* Single-use, stack-scoped handoff between an ordinary materialized combine
 * and its immediately following mixer on the same ordered GPU stream. No
 * session cache, allocation ownership, synchronization or state ABI change. */
typedef struct {
    const float *residual, *gamma, *normalized, *weights;
    float *partials;
    uint32_t rows;
} lie_qwen_hc_inject_ticket;
void lie_qwen_hc_inject_clear(lie_qwen_hc_inject_ticket *ticket);
bool lie_qwen_hc_inject_publish(lie_qwen_hc_inject_ticket *ticket,
    const float *residual,const float *gamma,const float *normalized,
    const float *weights,float *partials,uint32_t rows);
/* Consumes on success AND mismatch; a failed identity never survives a call. */
bool lie_qwen_hc_inject_take(lie_qwen_hc_inject_ticket *ticket,
    const float *residual,const float *gamma,const float *normalized,
    const float *weights,float *partials,uint32_t rows,bool eligible);
/* Distinct from the materialized ticket: the next mixer consumes the F32
 * deferred norm, not the half copy. Scale-buffer identity is part of the
 * contract. The ticket lives only across adjacent layers of one forward. */
typedef struct {
    lie_qwen_hc_norm_state norm;
    const float *weights;
    float *partials;
} lie_qwen_hc_deferred_inject_ticket;
void lie_qwen_hc_deferred_inject_clear(lie_qwen_hc_deferred_inject_ticket *ticket);
bool lie_qwen_hc_deferred_inject_publish(lie_qwen_hc_deferred_inject_ticket *ticket,
    const lie_qwen_hc_norm_state *norm,const float *weights,float *partials);
bool lie_qwen_hc_deferred_inject_take(lie_qwen_hc_deferred_inject_ticket *ticket,
    const lie_qwen_hc_norm_state *norm,const float *weights,float *partials,
    bool eligible);
/* Existing combine phase transition and F32-plus-half eligibility. Matrix-row
 * policy and immutable model capacities are supplied by the current caller. */
bool lie_qwen_hc_combine_begin(lie_qwen_hc_state *state,bool wide_mixer,
    bool matrix_rows,bool has_gamma,uint32_t rows,uint32_t max_batch,
    uint32_t hidden,uint32_t streams,size_t max_half_cols);
bool lie_qwen_hc_take_f32(lie_qwen_hc_state *state);
/* No pending MoE leaves both state and output untouched. A pending MoE clears
 * both flags before the fused combine/fallback is attempted. */
bool lie_qwen_hc_take_moe(lie_qwen_hc_state *state,bool *q2_half);
void lie_qwen_hc_publish_moe(lie_qwen_hc_state *state,bool is_block_output,bool compact_down);
bool lie_qwen_hc_take_shared_half(lie_qwen_hc_state *state);
#ifdef __cplusplus
}
#endif
#endif
