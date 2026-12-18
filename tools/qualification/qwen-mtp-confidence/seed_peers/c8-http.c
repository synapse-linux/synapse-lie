/* SPDX-License-Identifier: MIT */
/* Private HTTP qualification link. Keep host dispatch and validated IDs
 * observable without changing any choice or token. Never use for timings. */
#include "core_decode_internal.h"
#include "lie/hip_qwen_attention.h"
#include "lie/qwen_attention_model.h"
#include <inttypes.h>
#include <stdio.h>

/* The diagnostic link is the sole trace reader. Consume each record under
 * the existing owner gate so slow HTTP sampling cannot overflow the ring. */
lie_status __real_lie_core_set_schedule_mode(lie_core *, lie_schedule_mode, lie_error *);
lie_status __wrap_lie_core_set_schedule_mode(lie_core *w, lie_schedule_mode mode, lie_error *e) {
    lie_status rc = __real_lie_core_set_schedule_mode(w, mode, e);
    if (rc == LIE_OK && lie_core_trace_enable(w, true, NULL) != LIE_OK)
        fputs("G01_HTTP trace-error\n", stderr);
    return rc;
}

void __real_lie_scheduler_record(lie_scheduler *, const lie_schedule_event *);
void __wrap_lie_scheduler_record(lie_scheduler *s, const lie_schedule_event *event) {
    __real_lie_scheduler_record(s, event);
    lie_schedule_event row;
    lie_schedule_event_init(&row);
    if (lie_scheduler_next(s, &row) != 1 || s->info.trace_dropped || !row.clock_valid) {
        fputs("G01_HTTP trace-error\n", stderr);
        return;
    }
    flockfile(stderr);
    fprintf(stderr, "G01_HTTP trace %" PRIu64 " %d %d %u", row.serial, (int)row.kind,
            (int)row.status, row.rows);
    for (unsigned i = 0; i < row.rows; ++i)
        fprintf(stderr, " %" PRIu64 " %u %u %d", row.jobs[i], row.positions[i],
                row.tokens[i], (int)row.outcomes[i]);
    fputc('\n', stderr);
    funlockfile(stderr);
}

lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *prefix, size_t n,
                                        lie_error *error) {
    fprintf(stderr, "G01_HTTP begin %zu\n", n);
    lie_status status = __real_lie_sequence_prefill(s, prefix, n, error);
    fprintf(stderr, "G01_HTTP end %d\n", (int)status);
    return status;
}

bool __real_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *, bool);
bool __wrap_lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *r,
                                                   bool q4) {
    bool selected = __real_lie_qwen_attention_q4_c8_dense_prefill(r, q4);
    if (selected) fputs("G01_HTTP admitted\n", stderr);
    return selected;
}

bool __real_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *,
    const float *, const void *, const void *, const uint32_t *, uint32_t,
    float *, const uint32_t *, void *);
bool __wrap_lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan *plan,
    const float *q, const void *k, const void *v, const uint32_t *mask, uint32_t words,
    float *out, const uint32_t *pos, void *stream) {
    bool ok = __real_lie_hip_qwen_attention_head_triple(plan, q, k, v, mask, words, out, pos, stream);
    if (ok && !mask && !plan->noop && !plan->sparse && plan->heads_per_block == 3)
        fputs("G01_HTTP triple\n", stderr);
    return ok;
}

bool __real_lie_core_publish_decode_batch(lie_core *, lie_inference_row *, const size_t *,
    size_t, const bool *, const lie_core_decode_output *, lie_status, lie_error *, bool);
bool __wrap_lie_core_publish_decode_batch(lie_core *w, lie_inference_row *rows,
    const size_t *indices, size_t n, const bool *forced, const lie_core_decode_output *output,
    lie_status rc, lie_error *error, bool selected) {
    if (rc == LIE_OK) {
        for (size_t i = 0; i < n; ++i) {
            const lie_inference_row *r = &rows[i];
            if (!r->selected || r->outcome.status != LIE_OK) continue;
            for (size_t t = 0; t < r->outcome.result.emitted; ++t)
                fprintf(stderr, "G01_HTTP id %" PRIu64 " %d\n", w->jobs[indices[i]]->trace_id,
                        (int)r->burst.tokens[t]);
        }
    }
    return __real_lie_core_publish_decode_batch(w, rows, indices, n, forced, output,
                                                rc, error, selected);
}
