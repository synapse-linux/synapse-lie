/* SPDX-License-Identifier: MIT */
/* C8 diagnostic only. The preparation API has one owner. Emit after main
 * has joined that owner. Keep sequence IDs process-local. */
#include "lie/qwen_preparation.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint64_t sequence;
    size_t frontier;
    int hint, ready, status;
} read_event;

static read_event events[64];
static size_t used;

static void record(read_event e) {
    if (used == sizeof events / sizeof *events)
        abort();
    events[used++] = e;
}

lie_status __real_lie_qwen_preparation_lookahead(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint64_t, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_qwen_preparation_lookahead(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint64_t ticket, const int32_t *prefix,
    size_t count, lie_error *error) {
    lie_status rc = __real_lie_qwen_preparation_lookahead(p, s, ticket, prefix, count, error);
    record((read_event){s->sequence, count, 1, 0, rc});
    return rc;
}

lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *, size_t,
    const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t length, const int32_t *tokens, size_t count, uint64_t *ticket, lie_error *error) {
    bool ready = lie_qwen_preparation_has_lookahead(p, s);
    lie_status rc = __real_lie_qwen_preparation_submit(p, s, begin, history, length,
                                                      tokens, count, ticket, error);
    /* A detached exact hint must become a demand on successful submission. */
    if (ready && rc == LIE_OK && lie_qwen_preparation_has_lookahead(p, s))
        abort();
    record((read_event){s->sequence, begin + count, 0, ready, rc});
    return rc;
}

int __real_main(int, char **);
int __wrap_main(int argc, char **argv) {
    int rc = __real_main(argc, argv);
    uint64_t ids[8];
    size_t n = 0;
    for (size_t i = 0; i < used; ++i) {
        read_event e = events[i];
        size_t user = 0;
        while (user < n && ids[user] != e.sequence)
            ++user;
        if (user == n) {
            if (n == 8)
                abort();
            ids[n++] = e.sequence;
        }
        fprintf(stderr, "G01_READ [%zu,%zu,%d,%d,%d]\n", user, e.frontier,
                e.hint, e.ready, e.status);
    }
    return rc;
}
