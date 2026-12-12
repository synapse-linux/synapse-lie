/* SPDX-License-Identifier: MIT */
#include "lie/qwen_recurrent.h"
#include <assert.h>
#include <string.h>

/* Host addresses stand in for opaque device buffers. No model forward. */
typedef struct {
    unsigned copies, drains, fail_at;
    bool fail_drain;
} transfer;

static bool copy(void *ctx, float *to, const float *from, size_t bytes) {
    transfer *t = ctx;
    if (++t->copies == t->fail_at) return false;
    memcpy(to, from, bytes);
    return true;
}

static bool wait_for_stream(void *ctx) {
    transfer *t = ctx;
    ++t->drains;
    return !t->fail_drain;
}

int main(void) {
    float state[2][4] = {{1}, {2}}, conv[2][2] = {{3}, {4}};
    float row0[2][4] = {{11, 12, 13, 14}, {21, 22, 23, 24}};
    float history[2][2] = {{31, 32}, {41, 42}}, delta[2] = {51, 52};
    lie_qwen_linear_state layers[3] = {0};
    for (unsigned i = 0; i < 2; ++i) {
        lie_qwen_linear_state *l = &layers[2 * i]; /* attention gap */
        l->state = state[i];
        l->conv_state = conv[i];
        l->state_snapshots.rows[0] = row0[i];
        l->conv_snapshots.rows[0] = history[i];
        l->state_snapshots.rows[1] = &delta[i];
    }
    bool rotated = false;
    /* A missing final layer must leave the entire binding unchanged. */
    layers[2].conv_snapshots.rows[0] = NULL;
    assert(!lie_qwen_gdn_take_first(layers, 3, &rotated));
    assert(!rotated && layers[0].state == state[0]);
    layers[2].conv_snapshots.rows[0] = history[1];
    assert(lie_qwen_gdn_take_first(layers, 3, &rotated));
    assert(rotated && layers[0].state == row0[0] && layers[2].conv_state == history[1]);
    assert(!layers[1].state && layers[2].state_snapshots.rows[1] == &delta[1]);

    /* Next grouped call writes its first prefix to the other bank.
     * Two consecutive rejections restore the original graph addresses. */
    layers[0].state_snapshots.rows[0][0] = 77;
    assert(lie_qwen_gdn_take_first(layers, 3, &rotated));
    assert(!rotated && layers[0].state == state[0] && state[0][0] == 77);
    transfer t = {0};
    assert(lie_qwen_gdn_restore_views(layers, 3, &rotated, sizeof state[0],
            sizeof conv[0], &t, copy, wait_for_stream));
    assert(!t.copies && !t.drains);

    /* A failed submission or drain cannot publish a partially restored
     * session or allow the caller to retire the borrowed allocation. */
    assert(lie_qwen_gdn_take_first(layers, 3, &rotated));
    layers[2].state[3] = 88;
    t.fail_at = 3;
    assert(!lie_qwen_gdn_restore_views(layers, 3, &rotated, sizeof state[0],
            sizeof conv[0], &t, copy, wait_for_stream));
    assert(t.copies == 3 && t.drains == 1 && rotated && layers[2].state == row0[1]);
    t.fail_drain = true;
    assert(!lie_qwen_gdn_restore_views(layers, 3, &rotated, sizeof state[0],
            sizeof conv[0], &t, copy, wait_for_stream));
    assert(t.copies == 7 && t.drains == 2 && rotated && layers[0].conv_state == history[0]);
    t.fail_drain = false;
    assert(lie_qwen_gdn_restore_views(layers, 3, &rotated, sizeof state[0],
            sizeof conv[0], &t, copy, wait_for_stream));
    assert(t.copies == 11 && t.drains == 3 && !rotated);
    assert(memcmp(state, row0, sizeof state) == 0 && memcmp(conv, history, sizeof conv) == 0);
    for (unsigned i = 0; i < 2; ++i) {
        const lie_qwen_linear_state *l = &layers[2 * i];
        assert(l->state == state[i] && l->conv_state == conv[i]);
        assert(l->state_snapshots.rows[0] == row0[i] && l->conv_snapshots.rows[0] == history[i]);
        assert(l->state_snapshots.rows[1] == &delta[i] && delta[i] == 51 + i);
    }
    return 0;
}
