/* SPDX-License-Identifier: MIT */
#include "lie/qwen_mtp_batch.h"
#include "lie/qwen_mtp_length.h"

#include <assert.h>
#include <stdio.h>

static float expected(const void *state, uint32_t width) {
    assert(width == 1);
    return lie_qwen_mtp_length_expected(state, width);
}

/* A width-zero cycle still maintains predictor state. Use its own synthetic
 * duration, including that work. A width switch must not train either cost. */
static void replay(size_t count, uint32_t context) {
    lie_qwen_mtp_batch owner = {.policy = LIE_QWEN_MTP_POLICY_CACHED_VECTOR};
    lie_qwen_mtp_length sessions[8] = {0};
    lie_qwen_mtp_batch_row rows[8];
    for (size_t i = 0; i < count; ++i) {
        lie_qwen_mtp_length_init(&sessions[i], 2, (uint32_t)count);
        lie_qwen_mtp_length_set_exact_serial(&sessions[i], true);
        rows[i] = (lie_qwen_mtp_batch_row){&sessions[i], 1, 0};
    }
    const unsigned bin = context == 8192 ? 2 : 1;
    const lie_qwen_mtp_batch_cell *cell = &owner.cells[count - 1][bin];
    unsigned previous = 2;
    for (unsigned phase = 0; phase < 3; ++phase) {
        unsigned offers = 0;
        for (unsigned step = 0; step < 128; ++step) {
            unsigned width = lie_qwen_mtp_batch_choose(&owner, rows, count, context, expected);
            assert(width <= 1);
            if (step >= 64) offers += width;
            for (size_t i = 0; i < count; ++i) {
                if (width)
                    lie_qwen_mtp_length_observe(&sessions[i], phase != 1, 1, context);
                else
                    lie_qwen_mtp_length_observe_ar_token(&sessions[i]);
            }
            unsigned samples = cell->samples[width];
            const bool transition = previous != width;
            float ms = width ? 140.0F : 100.0F;
            lie_qwen_mtp_batch_observe(&owner, count, context, width, transition ? 999.0F : ms);
            assert(cell->samples[width] == samples + !transition);
            if (cell->samples[width]) assert(cell->milliseconds[width] == ms);
            previous = width;
        }
        /* Perfect, rejected, then perfect again. Both arms still get probes. */
        assert(offers > 0 && offers < 64);
        assert(phase == 1 ? offers < 32 : offers > 32);
        assert(cell->samples[0] && cell->samples[1]);
        lie_qwen_mtp_batch_skip_cycle(&owner);
        previous = 2;
    }
    rows[count - 1].budget = 0;
    assert(lie_qwen_mtp_batch_choose(&owner, rows, count, context, expected) == 0);
    assert(owner.cells[count - 1][3 - bin].cycles == 0);
    assert(owner.cells[0][bin].cycles == 0);
}

int main(void) {
    for (size_t n = 2; n <= 8; ++n) {
        replay(n, 8191);
        replay(n, 8192);
    }
    puts("C17 vector proposal pricing and transition checks passed. CPU fixtures only.");
    return 0;
}
