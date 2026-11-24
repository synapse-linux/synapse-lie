/* SPDX-License-Identifier: MIT */
/* Private diagnostic: target-law support of teacher-forced accepted tokens.
 * CPU work is sampling/history bookkeeping only, never a model forward. */
#ifndef LIE_QUAL_PREFIX_SUPPORT_TRACE_H
#define LIE_QUAL_PREFIX_SUPPORT_TRACE_H
#include "lie/sampling_distribution.h"
#include <stdbool.h>

typedef struct {
    size_t support_count, raw_rank, adjusted_rank;
    double accepted_probability, stop_probability;
    bool accepted_is_stop, dry_changed;
} lie_qual_prefix_support_row;

typedef struct {
    lie_dry_state *dry;
    lie_sampling_workspace entries;
    size_t vocabulary, expected, completed;
    uint32_t stop;
    bool failed, sealed;
} lie_qual_prefix_support;

/* Exact diagnostic law: T1/top-k20/top-p.95, neutral repeat/frequency/presence,
 * request-resolved DRY settings. Breakers are compiled by the caller from the
 * same tokenizer. No RNG draw; membership cannot prove original entropy/state.
 * All borrowed arguments are consumed synchronously; only owned state remains.
 * A refusal is sticky; complete means exactly expected distinct transitions. */
bool lie_qual_prefix_support_init(lie_qual_prefix_support *, size_t vocabulary,
    uint32_t stop, const lie_dry_options *, const lie_dry_breaker *, size_t breaker_count,
    const uint32_t *prompt, size_t prompt_count, size_t expected);
bool lie_qual_prefix_support_add(lie_qual_prefix_support *, size_t ordinal,
    const float *logits, size_t count, uint32_t accepted,
    lie_qual_prefix_support_row *out);
bool lie_qual_prefix_support_finish(lie_qual_prefix_support *);
void lie_qual_prefix_support_destroy(lie_qual_prefix_support *);
#endif
