/* SPDX-License-Identifier: MIT */
/* CPU ownership fixture. A scalar update stands in for device work. */
#include "lie/qwen_gdn_pair.h"
#include <assert.h>

typedef struct {
    unsigned applied, drained, fail_at;
    bool fail_wait;
} sink;

static bool apply(void *ctx, float *to, lie_qwen_rollback_rows rows) {
    sink *s = ctx;
    assert(to == rows.rows[0] && rows.rows[1] && !rows.rows[2]);
    if (++s->applied == s->fail_at) return false;
    *to += *rows.rows[1];
    return true;
}

static bool wait_for_stream(void *ctx) {
    sink *s = ctx;
    ++s->drained;
    return !s->fail_wait;
}

enum { WIDTH = 8288 };
static float banks[2][2 * WIDTH], state[2], history[2], saved[2];
static lie_qwen_linear_state layers[3];

static void issue(lie_qwen_gdn_pair *pair, unsigned step) {
    assert(lie_qwen_gdn_pair_begin(pair, layers, 3));
    assert(!lie_qwen_gdn_pair_begin(pair, layers, 3));
    assert(!lie_qwen_gdn_pair_flush(pair, layers, 3, NULL, NULL, NULL));
    for (unsigned i = 0; i < 2; ++i) {
        lie_qwen_rollback_rows views = {0};
        assert(lie_qwen_gdn_pair_bind(pair, layers + 2*i, &views));
        assert(views.rows[0] == banks[i] + (pair->issued - 1) * WIDTH);
        assert(views.rows[0] != views.rows[1] && !views.rows[2]);
        if (pair->pending) {
            assert(views.rows[1] == banks[i] + (pair->pending - 1) * WIDTH);
            state[i] += *views.rows[1];
        } else {
            assert(!views.rows[1]);
        }
        state[i] += 1;
        views.rows[0][0] = (float)(step * 2 + i);
        views.rows[0][WIDTH-1] = -1;
    }
}

static void history_test(unsigned mask, unsigned cut) {
    lie_qwen_gdn_pair pair = {0};
    float expected[2] = {0};
    state[0] = state[1] = 0;
    for (unsigned step = 1; step <= 8; ++step) {
        issue(&pair, step);
        const unsigned keep = 1 + ((mask >> (step-1)) & 1);
        assert(!lie_qwen_gdn_pair_finish(&pair, 0) && !lie_qwen_gdn_pair_finish(&pair, 3));
        assert(lie_qwen_gdn_pair_finish(&pair, keep));
        assert(!lie_qwen_gdn_pair_finish(&pair, keep));
        for (unsigned i = 0; i < 2; ++i) {
            assert(state[i] == expected[i] + 1);
            expected[i] = state[i] + (keep == 2 ? (float)(step * 2 + i) : 0);
        }
        if (step == cut || step == 8) {
            sink s = {0};
            assert(lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
            assert(lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
            assert(s.applied == 2 * (keep - 1) && s.drained == keep - 1);
            assert(state[0] == expected[0] && state[1] == expected[1]);
        }
    }
}

/* Halo Q2 width probes, calls 82 and 83. User 7 has room for only
 * one token at call 84. The transition to the ordinary target occurs
 * while all eight sessions are still present. Model a single layer
 * independently for each user so swapping two pending banks is visible. */
static void mixed_last_position(void) {
    static float storage[8][2 * WIDTH];
    static const unsigned keep[2][8] = {
        {1, 1, 2, 2, 2, 2, 2, 2},
        {1, 2, 1, 2, 1, 1, 2, 2}
    };
    float live[8] = {0}, conv[8] = {0}, prior[8] = {0}, expected[8] = {0};
    lie_qwen_gdn_pair pairs[8] = {0};
    lie_qwen_linear_state layer[8] = {0};
    for (unsigned i = 0; i < 8; ++i) {
        layer[i] = (lie_qwen_linear_state){
            .state = &live[i], .state_snapshots.rows = {storage[i]},
            .conv_state = &conv[i], .conv_snapshots.rows = {&prior[i]}
        };
    }
    for (unsigned step = 0; step < 2; ++step) {
        assert(lie_qwen_gdn_pair_shape(8, 16, 16, 48, 128, 4));
        for (unsigned i = 0; i < 8; ++i) {
            lie_qwen_rollback_rows views = {0};
            assert(lie_qwen_gdn_pair_begin(&pairs[i], &layer[i], 1));
            assert(lie_qwen_gdn_pair_bind(&pairs[i], &layer[i], &views));
            if (views.rows[1]) live[i] += *views.rows[1];
            assert(live[i] == expected[i]);
            live[i] += 1;
            *views.rows[0] = (float)(step * 8 + i + 1);
            assert(lie_qwen_gdn_pair_finish(&pairs[i], keep[step][i]));
            expected[i] += 1 + (keep[step][i] == 2 ? (float)(step * 8 + i + 1) : 0);
        }
    }
    assert(!lie_qwen_gdn_pair_shape(8, 15, 16, 48, 128, 4));
    sink s = {0};
    for (unsigned i = 0; i < 8; ++i) {
        assert(lie_qwen_gdn_pair_flush(&pairs[i], &layer[i], 1, &s, apply, wait_for_stream));
        assert(!pairs[i].pending && !pairs[i].issued && live[i] == expected[i]);
    }
    assert(s.applied == 4 && s.drained == 4);
    /* A second materialization with the seven survivors must be a no-op. */
    for (unsigned i = 0; i < 8; ++i) {
        if (i == 6) continue;
        assert(lie_qwen_gdn_pair_flush(&pairs[i], &layer[i], 1, &s, apply, wait_for_stream));
        assert(live[i] == expected[i]);
    }
    assert(s.applied == 4 && s.drained == 4);
}

/* Calls 85–93 in the same probes. Index by user, never by packed row.
 * User 3 ends on an accepted second token at 85. Its bank must survive
 * the other six users' subsequent work until its own export or reset. */
static void shrinking_groups(void) {
    static const char emitted[][9] = {
        "222122-2", "12-122-2", "21-212-1", "11-211-1", "1--212-2",
        "2--111-2", "1---21-2", "----11-2", "----21--"
    };
    static const unsigned positions[] = {14, 12, 12, 11, 10, 9, 7, 6, 3};
    static float storage[8][2 * WIDTH];
    float live[8] = {0}, conv[8] = {0}, prior[8] = {0}, expected[8] = {0};
    lie_qwen_gdn_pair pairs[8] = {0};
    lie_qwen_linear_state layer[8] = {0};
    for (unsigned i = 0; i < 8; ++i) {
        layer[i] = (lie_qwen_linear_state){
            .state = &live[i], .state_snapshots.rows = {storage[i]},
            .conv_state = &conv[i], .conv_snapshots.rows = {&prior[i]}
        };
    }
    sink s = {0};
    for (unsigned step = 0; step < sizeof positions / sizeof *positions; ++step) {
        unsigned width = 0;
        for (unsigned i = 0; i < 8; ++i) width += emitted[step][i] != '-';
        bool paired = lie_qwen_gdn_pair_group_shape(width, positions[step], 16, 48, 128, 4);
        assert(paired == (step < 3 || step == 4 || step == 7));
        for (unsigned i = 0; i < 8; ++i) {
            if (emitted[step][i] == '-') continue;
            const unsigned keep = emitted[step][i] - '0';
            const float delta = (float)(8 * step + i + 1);
            if (paired) {
                lie_qwen_rollback_rows views = {0};
                assert(lie_qwen_gdn_pair_begin(&pairs[i], &layer[i], 1));
                assert(lie_qwen_gdn_pair_bind(&pairs[i], &layer[i], &views));
                if (views.rows[1]) live[i] += *views.rows[1];
                assert(live[i] == expected[i]);
                live[i] += 1;
                *views.rows[0] = delta;
                assert(lie_qwen_gdn_pair_finish(&pairs[i], keep));
            } else {
                assert(lie_qwen_gdn_pair_flush(&pairs[i], &layer[i], 1, &s, apply, wait_for_stream));
                assert(live[i] == expected[i]);
                live[i] += 1 + (keep == 2 ? delta : 0);
            }
            expected[i] += 1 + (keep == 2 ? delta : 0);
        }
        assert(pairs[2].pending && live[2] == 1 && expected[2] == 4);
    }
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i < 8; ++i) {
            assert(lie_qwen_gdn_pair_flush(&pairs[i], &layer[i], 1, &s, apply, wait_for_stream));
            assert(live[i] == expected[i] && !pairs[i].pending);
        }
        /* Three at call 88, three at 90, one at 93 and one at export. */
        assert(s.applied == 8 && s.drained == 8);
    }
}

int main(void) {
    mixed_last_position();
    shrinking_groups();
    for (unsigned count = 0; count <= 9; ++count) {
        for (unsigned rows = 0; rows <= 18; ++rows) {
            assert(lie_qwen_gdn_pair_shape(count,rows,16,48,128,4) == (count == 8 && rows == 16));
            assert(lie_qwen_gdn_pair_group_shape(count,rows,16,48,128,4) ==
                   (count >= 2 && count <= 8 && rows == count * 2));
        }
    }
    assert(!lie_qwen_gdn_pair_group_shape(UINT32_MAX,UINT32_MAX - 1,16,48,128,4));
    assert(!lie_qwen_gdn_pair_group_shape(6,12,16,48,128,3));
    assert(!lie_qwen_gdn_pair_group_shape(6,12,16,32,128,4));
    assert(!lie_qwen_gdn_pair_shape(8,16,8,48,128,4));
    assert(!lie_qwen_gdn_pair_shape(8,16,16,48,64,4));
    assert(lie_qwen_gdn_rollback_floats(1,16,48,128) == WIDTH);
    for (unsigned i = 0; i < 2; ++i) {
        layers[2*i] = (lie_qwen_linear_state){
            .state = state+i, .conv_state = history+i, .state_snapshots.rows = {banks[i]},
            .conv_snapshots.rows = {saved+i}
        };
    }
    for (unsigned mask = 0; mask < 256; ++mask)
        for (unsigned cut = 1; cut <= 8; ++cut) history_test(mask, cut);

    for (unsigned fail = 0; fail <= 2; ++fail) {
        lie_qwen_gdn_pair pair = {0};
        issue(&pair, 1);
        assert(lie_qwen_gdn_pair_finish(&pair, 2));
        sink s = {.fail_at=fail, .fail_wait=fail == 0};
        assert(!lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
        assert(!lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
        assert(!lie_qwen_gdn_pair_begin(&pair, layers, 3));
        assert(s.applied == (fail ? fail : 2) && s.drained == 1);
    }
    lie_qwen_gdn_pair pair = {0};
    issue(&pair, 2);
    /* Cancellation discards the session. A half-written issue cannot be exported. */
    sink s = {0};
    assert(!lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
    pair = (lie_qwen_gdn_pair){0};
    assert(lie_qwen_gdn_pair_flush(&pair, layers, 3, &s, apply, wait_for_stream));
    assert(!s.applied && !s.drained);
    layers[2].state_snapshots.rows[0] = NULL;
    assert(!lie_qwen_gdn_pair_begin(&pair, layers, 3) && !pair.issued);
    return 0;
}
