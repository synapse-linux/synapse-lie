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

int main(void) {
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
