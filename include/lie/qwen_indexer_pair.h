/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_PAIR_H
#define LIE_QWEN_INDEXER_PAIR_H
#include "lie/qwen_indexer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed, disjoint spans. Position is ordered device state; its contents
 * retain the native causal/capacity precondition and are never read on CPU. */
typedef struct {
    const float *query;
    const void *keys;
    uint32_t *mask;
    float *scores;
    const uint32_t *position;
    size_t query_bytes, key_bytes, mask_bytes, score_bytes;
    uint32_t rows, first_token, ratio, budget, mask_words, max_blocks;
} lie_qwen_indexer_pair_binding;
bool lie_qwen_indexer_pair_plan_make(const lie_qwen_indexer_pair_binding *,
                                    lie_qwen_indexer_plan *);
/* Same borrowed-span validation, with four adjacent queries per score CTA.
 * A plan describes launch geometry; the shared selector admits model scope. */
bool lie_qwen_indexer_float_carry_plan_make(const lie_qwen_indexer_pair_binding *,
                                           lie_qwen_indexer_plan *);
/* Shared binding geometry. The private query-pair selector's 8K..32K interval
 * is a hypothesis to check in the model sweep, not a globally admitted
 * crossover. Qualification is keyed to the full 2048-row ordinary-prefill
 * call and its 512-row scoring chunks. Captured/middle/decode routes stay
 * native. Failure/unsupported scope selects native before any publication. */
typedef struct {
    uint32_t batch_rows, start, rows, first_token;
    uint32_t heads, dim, ratio, budget, mask_words, max_blocks;
    bool enabled, qualified_target, ordinary_prefill, captured;
} lie_qwen_indexer_pair_request;
bool lie_qwen_indexer_pair_select(const lie_qwen_indexer_pair_request *);
/* R295/R403 qualify the two-query carry component/model envelope. R419
 * qualifies four-query component reuse; its model delivery is a separate
 * comparison within the same PP2048 physical8K..256K guard on gfx1151.
 * Normal and private diagnostic callers share this guard. Neither selector
 * admits decode, speculation, captured model calls or unqualified targets. */
bool lie_qwen_indexer_float_carry_select(const lie_qwen_indexer_pair_request *);
/* Enqueue only, without allocation, synchronization or last-error query.
 * A refused binding submits nothing. Accepted work must not fall back to
 * another producer after an execution failure. */
bool lie_hip_qwen_indexer_pair(const lie_qwen_indexer_pair_binding *, void *stream);
bool lie_hip_qwen_indexer_float_carry(const lie_qwen_indexer_pair_binding *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
