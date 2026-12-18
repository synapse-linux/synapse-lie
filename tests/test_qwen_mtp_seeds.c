/* SPDX-License-Identifier: MIT */
#include "lie/qwen_mtp_length.h"
#include <assert.h>

static void check_mask(size_t count, unsigned mask) {
    lie_qwen_mtp_length owners[8] = {0};
    const lie_qwen_mtp_length *rows[8];
    size_t ready = 0;
    for (size_t i = 0; i < count; ++i) {
        rows[i] = &owners[i];
        lie_qwen_mtp_length_init(&owners[i], 2, (uint32_t)count);
        if (mask & (1u << i)) {
            if (i & 1u) lie_qwen_mtp_length_observe(&owners[i], 0, 1, 8192);
            else lie_qwen_mtp_length_observe_ar_token(&owners[i]);
            ++ready;
        }
    }
    lie_qwen_mtp_seed_groups groups = {0};
    bool split = lie_qwen_mtp_split_seeds(rows, count, &groups);
    assert(split == (ready >= 2 && ready < count));
    if (!split) return;
    assert(groups.ready_count == ready && groups.initial_count == count - ready);
    size_t r = 0, s = 0;
    for (size_t i = 0; i < count; ++i) {
        if (mask & (1u << i)) assert(groups.ready[r++] == i);
        else assert(groups.initial[s++] == i);
    }
    /* A vector subgroup cannot split again. A new prompt must re-seed. */
    const lie_qwen_mtp_length *peers[8];
    for (size_t i = 0; i < ready; ++i) peers[i] = rows[groups.ready[i]];
    assert(!lie_qwen_mtp_split_seeds(peers, ready, &groups));
    for (size_t i = 0; i < count; ++i) lie_qwen_mtp_length_reset(&owners[i]);
    assert(!lie_qwen_mtp_split_seeds(rows, count, &groups));
}

static void check_transition_guards(void) {
    lie_qwen_mtp_length ready;
    lie_qwen_mtp_length_init(&ready, 2, 8);
    lie_qwen_mtp_length_set_exact_serial(&ready, true);
    lie_qwen_mtp_length_observe(&ready, 1, 1, 2048);
    for (unsigned i = 0; i < 10; ++i) {
        lie_qwen_mtp_length test = ready;
        size_t tokens = 2050;
        uint32_t predictor = 2048;
        switch (i) {
        case 0: lie_qwen_mtp_length_reset(&test); break;
        case 1: lie_qwen_mtp_length_invalidate_ds4_draft(&test); break;
        case 2: assert(lie_qwen_mtp_length_restore(&test, &ready.state)); break;
        case 3: test.concurrency = 1; break;
        case 4: lie_qwen_mtp_length_set_exact_serial(&test, false); break;
        case 5: lie_qwen_mtp_length_set_ds4_depth(&test, 3); break;
        case 6: tokens = 2048; break;
        case 7: tokens = 2051; break;
        case 8: predictor = 2047; break;
        case 9: predictor = 2049; break;
        }
        lie_qwen_mtp_length_enter_from_batch(&test, 2048, tokens, predictor);
        assert(test.ds4_cycle_enabled && !test.ds4_pending_valid);
        assert(lie_qwen_mtp_length_choose(&test, 2, (uint32_t)tokens) == 0);
    }
    lie_qwen_mtp_length_set_ds4_cycle(&ready, true);
    lie_qwen_mtp_length_set_ds4_pending(&ready, 2050, 7);
    lie_qwen_mtp_length_enter_from_batch(&ready, 2048, 2050, 2048);
    int32_t parent = -1;
    assert(lie_qwen_mtp_length_get_ds4_pending(&ready, 2050, &parent) && parent == 7);
}

int main(void) {
    check_transition_guards();
    for (size_t n = 1; n <= 8; ++n)
        for (unsigned mask = 0; mask < (1u << n); ++mask)
            check_mask(n, mask);
    lie_qwen_mtp_seed_groups groups = {0};
    const lie_qwen_mtp_length *rows[3] = {0};
    assert(!lie_qwen_mtp_split_seeds(rows, 0, &groups));
    assert(!lie_qwen_mtp_split_seeds(rows, 9, &groups));
    assert(!lie_qwen_mtp_split_seeds(rows, 3, &groups));
    assert(!lie_qwen_mtp_split_seeds(NULL, 3, &groups));
    assert(!lie_qwen_mtp_split_seeds(rows, 3, NULL));
    return 0;
}
