/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_WEIGHT_AHEAD_H
#define LIE_QWEN_WEIGHT_AHEAD_H
#include "lie/qwen_model_weights.h"
#include "lie/weight_ahead.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Original _Reader.layer_names in checkpoint insertion order, excluding
 * .ngram_embedding. table tensors. layer>=0 selects a decoder; -1 selects
 * loaded MTP. Keys are the immutable sorted checkpoint indices. Metadata only.
 * NULL output/capacity0 obtains the count. All output/source parents remain
 * borrowed through submitted reads and consumer loans. */
lie_status lie_qwen_weight_ahead_layer(const lie_qwen_model_weights *,int32_t layer,
    lie_weight_run_item *out,uint32_t capacity,uint32_t *count,lie_error *);
/* Queue current and next original groups using caller-owned metadata scratch.
 * Each group is an independent original queue call/run-grouping domain, never
 * one combined call. A failed next admission retains already-started current
 * work for checked close. Last decoder includes MTP only when loaded. MTP has
 * no next group. */
lie_status lie_qwen_weight_ahead_queue(const lie_qwen_model_weights *,lie_weight_ahead *,int32_t layer,
    lie_weight_run_item *scratch,uint32_t capacity,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
