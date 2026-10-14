/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROMPT_POLICY_H
#define LIE_PROMPT_POLICY_H
#include "lie/core.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PROMPT_POLICY_MAX 16u
typedef struct {
    uint32_t rows,live_rows,minimum,ends,guard;
    double share;
} lie_prompt_policy_options;
typedef struct {
    double round_seconds,row_seconds;
    uint32_t has_round,has_row;
} lie_prompt_policy_timing;
typedef struct {
    uint32_t slot,start,length,next_stop,background;
    uint64_t arrival,passed;
} lie_prompt_policy_request;
typedef struct {uint32_t slot,start,rows,logits;} lie_prompt_policy_piece;
/* Model/platform-independent original pass_limit, _order, _pieces and _timed.
 * Caller owns request/state metadata; these functions allocate no memory and
 * perform no model arithmetic, I/O, wait or worker submission. Stable arrival
 * breaks equal priority/remaining-row keys. next_stop=0 means the prompt end.
 * Selection is read-only: only the actual submitted pass advances passed.
 * Refusal preserves destinations, including *count and timing observations. */
lie_status lie_prompt_policy_limit(const lie_prompt_policy_options *,const lie_prompt_policy_timing *,uint32_t live,uint32_t *,lie_error *);
lie_status lie_prompt_policy_select(const lie_prompt_policy_options *,const lie_prompt_policy_timing *,uint32_t live,const lie_prompt_policy_request *,uint32_t,lie_prompt_policy_piece *,uint32_t capacity,uint32_t *count,lie_error *);
/* Original _read_ahead: only selected unfinished prompts, each with its full
 * configured row width. This forecasts metadata, without submitting I/O or
 * consuming scheduling credits. Caller omits prompts without ngram history. */
lie_status lie_prompt_policy_forecast(uint32_t rows,const lie_prompt_policy_request *,uint32_t requests,const lie_prompt_policy_piece *,uint32_t selected,lie_prompt_policy_piece *,uint32_t capacity,uint32_t *count,lie_error *);
lie_status lie_prompt_policy_timed(lie_prompt_policy_timing *,double seconds,uint32_t prompt_rows,lie_error *);
/* Pinned converged MultiDecoder.round returns after grammar preparation if
 * every previously live decode stream failed. The next round owns make_room
 * and any new prompt selection. */
lie_status lie_prompt_policy_after_grammar(uint32_t selected_live,uint32_t ready_live,
    uint32_t *return_round,lie_error *);
/* Pinned converged C1 MultiDecoder.round/_fill continuation after one pass.
 * The scheduler counts foreground requests waiting for admission, including
 * its one held NoRoom request. Only a new queued foreground request makes
 * _fill yield; a held request alone does not. A newly joined decoder remains
 * inside the same round, so its next step skips make_room/admission. */
lie_status lie_prompt_policy_fill_continue(uint32_t live_before,uint32_t selected_pieces,
    uint32_t live_after,uint32_t waiting_foreground,uint32_t held_foreground,
    uint32_t *continue_round,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
