/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_PLE_ROWS_H
#define LIE_CUDA_QWEN4EXP_PLE_ROWS_H
#include "lie/cuda_qwen_state.h"
#include "lie/qwen4exp_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Plan the exact physical BF16 PLE table rows for an ACTIVE state window.
 * Uses the pinned model's explicit head vocabularies, offsets and hash
 * multipliers plus the state's newest-first history and active host tokens.
 * No I/O, allocation, CUDA work, history mutation or publication occurs. */
lie_status lie_cuda_qwen4exp_ple_rows_plan(const lie_qwen4exp_gguf *,
    lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t *row_ids,
    size_t row_id_capacity,uint32_t *row_count,lie_error *);

/* Forecast a following chunk from the active window's uncommitted raw tail.
 * EOS remains in that tail: the original planner applies segment reset when
 * hashing each next token. Does not publish history or consume a state ticket.
 * Invalid spans, token IDs or capacity leave both output fields untouched. */
lie_status lie_cuda_qwen4exp_ple_rows_forecast(const lie_qwen4exp_gguf *,
    lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,const int32_t *next_tokens,
    uint32_t next_rows,uint32_t *row_ids,size_t row_id_capacity,
    uint32_t *row_count,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
