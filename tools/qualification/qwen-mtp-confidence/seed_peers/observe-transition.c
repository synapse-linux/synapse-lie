/* SPDX-License-Identifier: MIT */
/* Test-only. Observe the actual predictor rewind on a single row. */
#include "lie/qwen_mtp_length.h"
#include <stdio.h>
#include <inttypes.h>
void __real_lie_qwen_mtp_length_enter_from_batch(lie_qwen_mtp_length *, uint32_t, size_t, uint32_t);
void __wrap_lie_qwen_mtp_length_enter_from_batch(lie_qwen_mtp_length *p, uint32_t base, size_t tokens, uint32_t predictor) {
    unsigned previous = p->batch_seeded;
    __real_lie_qwen_mtp_length_enter_from_batch(p, base, tokens, predictor);
    fprintf(stderr, "G01_RESUME [%" PRIu32 ",%zu,%" PRIu32 ",%u,%u,%u]\n",
        base, tokens, predictor, previous, (unsigned)p->ds4_seeded, (unsigned)p->ds4_pending_valid);
}
