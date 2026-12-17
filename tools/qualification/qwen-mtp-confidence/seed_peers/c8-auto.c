/* SPDX-License-Identifier: MIT */
/* Private host observation only. Forward the real dispatch decisions unchanged.
 * The native benchmark uses one owner and one full prompt call per cold user. */
#include "lie/executor.h"
#include "lie/hip_qwen_attention.h"
#include "lie/qwen_attention_model.h"
#include <stdio.h>
#include <stdlib.h>

static _Thread_local struct {
    lie_sequence *sequence;
    unsigned rows, decisions, admitted, triples;
    bool executing, returned;
} scope;

void __real_lie_sequence_isolated_prefill(lie_sequence *, bool);
void __wrap_lie_sequence_isolated_prefill(lie_sequence *sequence, bool active) {
    if (!sequence || scope.executing) abort();
    if (active) {
        if (scope.sequence) abort();
        scope.sequence = sequence;
    }
    __real_lie_sequence_isolated_prefill(sequence, active);
    if (!active) {
        if (sequence != scope.sequence || !scope.returned) abort();
        fprintf(stderr, "G01_C8_AUTO [%u,%u,%u,%u]\n", scope.rows, scope.decisions,
                scope.admitted, scope.triples);
        scope.sequence = NULL;
        scope.rows = scope.decisions = scope.admitted = scope.triples = 0;
        scope.returned = false;
    }
}

lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *sequence, const int32_t *prefix,
                                      size_t n, lie_error *error) {
    if (scope.sequence != sequence || scope.executing || scope.returned || n != 2048) abort();
    scope.rows = (unsigned)n;
    scope.executing = true;
    lie_status rc = __real_lie_sequence_prefill(sequence, prefix, n, error);
    scope.executing = false;
    scope.returned = true;
    return rc;
}

bool __real_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *, bool);
bool __wrap_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *r,
                                                  bool q4) {
    bool enabled = __real_lie_qwen_attention_q4_c8_dense_prefill(r, q4);
    if (enabled && !scope.executing) abort();
    if (scope.executing) {
        ++scope.decisions;
        if (enabled) ++scope.admitted;
    }
    return enabled;
}

bool __real_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *,
    const float *, const void *, const void *, const uint32_t *, uint32_t,
    float *, const uint32_t *, void *);
bool __wrap_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *plan,
    const float *q, const void *k, const void *v, const uint32_t *mask, uint32_t words,
    float *out, const uint32_t *pos, void *stream) {
    bool ok = __real_lie_hip_qwen_attention_head_triple(plan, q, k, v, mask, words, out, pos, stream);
    if (ok && !mask && !plan->noop && !plan->sparse && plan->heads_per_block == 3) {
        if (!scope.executing) abort();
        ++scope.triples;
    }
    return ok;
}
