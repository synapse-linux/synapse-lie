/* SPDX-License-Identifier: MIT */
/* CPU fixture. Build with -ffunction-sections and -Wl,--gc-sections. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include "choices.c"

bool observed_chunk(uint32_t start, uint32_t n, uint32_t capacity, bool extended) {
    assert(n == CHUNK && capacity == 262273);
    return extended || start < 4 * CHUNK;
}

int main(void) {
    for (unsigned k = 0; k < 2; k++) {
        assert(setenv("G01_ONLY_LATE_CHUNK", k ? "6" : "5", 1) == 0);
        for (unsigned i = 0; i < POINTS; ++i) {
            for (int ext = 0; ext < 2; ++ext) {
                bool got = __wrap_lie_qwen_q4_prefill_chunk_selected(i*CHUNK, CHUNK, 262273, ext);
                assert(got == (i < 4 || (ext && i == k + 4)));
            }
        }
    }
    static float x[VOCAB];
    x[11] = 9;
    x[1789] = 10;
    lie_sampling_observation r = {.kind = LIE_SAMPLING_OBSERVE_TARGET_DRAW,
                                  .logits = x, .logit_count = VOCAB, .token = 1789};
    lie_core_sampling_event e = {.kind = LIE_CORE_SAMPLING_DECISION,
                                 .decision = &r, .position_before = 6 * CHUNK};
    count = 5 * GEN;
    observe(NULL, &e);
    assert(!invalid && count == 5 * GEN + 1);
    observe(NULL, &e);
    assert(invalid);
    invalid = false;
    ++e.position_before;
    e.forced = true;
    observe(NULL, &e);
    assert(invalid);
    invalid = e.forced = false;
    x[VOCAB-1] = NAN;
    observe(NULL, &e);
    assert(invalid);
    invalid = false;
    e.kind = LIE_CORE_SAMPLING_MISSED;
    observe(NULL, &e);
    assert(invalid);
    return 0;
}
