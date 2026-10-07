/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROBABILITIES_H
#define LIE_PROBABILITIES_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PROBABILITIES_ABI 1u
typedef struct lie_probabilities lie_probabilities;
typedef struct {
    uint32_t abi_version,struct_bytes,top,vocabulary,count;
    uint64_t start;
    size_t metadata_budget_bytes;
} lie_probabilities_options;
typedef struct {
    uint64_t position;
    int32_t token;
    float logprob;
    uint32_t top_count;
    const int64_t *top_ids;
    const float *top_values;
} lie_probability_row;
typedef struct {
    uint64_t position;
    int32_t token;
    float logprob;
    uint32_t ids_count,values_count;
    const int64_t *top_ids;
    const float *top_values;
} lie_probability_observation;
typedef struct {
    uint64_t start;
    uint32_t count,top,top_capacity,stored_rows,holds;
    size_t metadata_bytes;
} lie_probabilities_status;
/* TensorFold17c73e18 engine.probabilities.Probabilities, shared C17 metadata.
 * Stores completed original F32 logprobs and I64 alternatives by absolute
 * position across replay. No logits, reduction, model forward, HTTP, clock,
 * callback or allocation after create. Finite values compare numerically,
 * including +0==-0, as Python float equality. Exclusive caller. */
lie_status lie_probabilities_plan(const lie_probabilities_options *,size_t *,lie_error *);
lie_status lie_probabilities_create(const lie_probabilities_options *,lie_probabilities **,lie_error *);
/* Process rows in input order. Outside-range positions are ignored before
 * inspecting their alternatives. In-range nonfinite, unequal strict pair
 * counts, or changed replay rows fail. Earlier rows remain stored on failure,
 * matching the original collector. Inputs must be disjoint from owned storage. */
lie_status lie_probabilities_add(lie_probabilities *,const lie_probability_observation *,uint32_t,lie_error *);
/* All first n positions must exist, then their chosen IDs must match emitted
 * tokens. Output/inner rows are borrowed until add/close; refusal preserves it. */
lie_status lie_probabilities_emitted(lie_probabilities *,const int32_t *,uint32_t,const lie_probability_row **,lie_error *);
lie_status lie_probabilities_snapshot(lie_probabilities *,lie_probabilities_status *,lie_error *);
lie_status lie_probabilities_vocabulary(lie_probabilities *,uint32_t *,lie_error *);
/* Retained provider owners prevent premature collector close. Shared across
 * continued Streams: they replay into the SAME collector, unlike CopyIndex. */
lie_status lie_probabilities_hold(lie_probabilities *,lie_error *);
lie_status lie_probabilities_release(lie_probabilities *,lie_error *);
lie_status lie_probabilities_close(lie_probabilities **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
