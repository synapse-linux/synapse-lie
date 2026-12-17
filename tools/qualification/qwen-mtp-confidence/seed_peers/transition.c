/* SPDX-License-Identifier: MIT */
/* Replay one decision at a time from the recorded control history.
 * The trace supplies the decision to accept or reject. No model forward. */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <stdio.h>

static lie_status events(void *context, lie_qwen_decode_prepare_action op,
    lie_qwen_decode_prepare_state *row, lie_error *error) {
    (void)error;
    if (op == LIE_QWEN_PREPARE_FACTS) {
        row->context_tokens = *(const unsigned *)context;
        row->max_speculative = row->has_batch_drafts ? 2 : 3;
    }
    return LIE_OK;
}

static unsigned width(lie_qwen_mtp_length *policy, unsigned capacity,
    unsigned base, unsigned limit, unsigned configured, bool vector) {
    lie_qwen_decode_prepare_state row = {
        .max_tokens=limit, .has_result=true, .history_tokens=base, .mtp_enabled=true,
        .defer_head=vector, .has_batch_drafts=vector, .batch_drafts=configured
    };
    lie_qwen_mtp_length_set_exact_serial(policy, vector);
    assert(lie_qwen_decode_prepare(policy, &row, events, &capacity, NULL) == LIE_OK);
    assert(row.base == base && row.width > 0 && row.width <= limit);
    return (unsigned)row.width;
}

int main(void) {
    lie_qwen_mtp_length control;
    unsigned capacity, base, limit, vector, configured, seeded, observed, accepted;
    unsigned previous = 0, next = 2176;
    int fields;
    while ((fields = scanf("%u%u%u%u%u%u%u%u", &capacity, &base, &limit, &vector,
                           &configured, &seeded, &observed, &accepted)) != EOF) {
        assert(fields == 8);
        if (next == 2176) {
            assert(base == 2048);
            lie_qwen_mtp_length_init(&control, 7, 8);
            previous = 0;
        } else {
            assert(base == next);
        }
        assert(vector <= 1 && vector == configured && accepted < observed);
        lie_qwen_mtp_length candidate = control;
        /* Predictor position is inferred from the verifier rewind contract.
         * Each branch sees the same preceding tokens and the same grant. */
        if (!vector && !control.ds4_cycle_enabled && limit > 1 && control.batch_seeded)
            lie_qwen_mtp_length_enter_from_batch(&candidate, previous, base, previous);
        else
            lie_qwen_mtp_length_set_ds4_cycle(&candidate, !vector);
        lie_qwen_mtp_length_set_ds4_cycle(&control, !vector);
        assert(seeded == control.ds4_seeded);
        assert(width(&control, capacity, base, limit, configured, vector) == observed);
        printf("%u\n", width(&candidate, capacity, base, limit, configured, vector));
        if (observed > 1)
            lie_qwen_mtp_length_observe(&control, accepted, observed-1, base);
        else
            lie_qwen_mtp_length_observe_ar_token(&control);
        previous = base;
        next = base + 1 + accepted;
        assert(next <= 2176);
    }
    assert(!ferror(stdin) && next == 2176);
    return 0;
}
