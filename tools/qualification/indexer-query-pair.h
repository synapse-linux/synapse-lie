/* SPDX-License-Identifier: MIT */
#ifndef LIE_INDEXER_QUERY_PAIR_QUALIFICATION_H
#define LIE_INDEXER_QUERY_PAIR_QUALIFICATION_H
#include "lie/qwen_indexer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private borrowed views. Position contents obey the native causal-capacity
 * contract and may change in an ordered captured graph; no host read/sync. */
typedef struct {
    const float *query;
    const void *keys;
    uint32_t *mask;
    float *scores;
    const uint32_t *position;
    size_t query_bytes, key_bytes, mask_bytes, score_bytes;
    uint32_t rows, first_token, ratio, budget, mask_words, max_blocks;
} lie_indexer_pair_binding;
bool lie_indexer_pair_plan_make(const lie_indexer_pair_binding *, lie_qwen_indexer_plan *);
bool lie_qualify_indexer_query_pair(const lie_indexer_pair_binding *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
