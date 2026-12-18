/* SPDX-License-Identifier: MIT */
/* CPU control fixture for the private wrapper. No model execution. */
#define _POSIX_C_SOURCE 200809L
#include "force.c"
#include <assert.h>

struct lie_sequence { int calls, reads, forced; int32_t pending; };
static int fault;

lie_status lie_sequence_logits(lie_sequence *s, float *scores, size_t cap, size_t *n, lie_error *e) {
    (void)e;
    assert(cap == VOCAB && s->calls == s->forced);
    memset(scores, 0, cap * sizeof(*scores));
    scores[1] = fault == 1 ? NAN : 1;
    *n = fault == 2 ? cap - 1 : cap;
    ++s->reads;
    return LIE_OK;
}

lie_status lie_sequence_force_next_token(lie_sequence *s, int32_t id, lie_error *e) {
    (void)e;
    if (fault == 3) return LIE_CANCELLED;
    assert(s->calls == s->forced && id == targets[s->calls]);
    s->pending = id;
    ++s->forced;
    return LIE_OK;
}

lie_status __real_lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    (void)e;
    if (fault == 4) return LIE_CANCELLED;
    ++s->calls;
    *out = (lie_decode_result){s->pending + (fault == 5), 1, 0, PREFIX + s->calls};
    return LIE_OK;
}

int main(void) {
    struct lie_sequence s = {0};
    lie_decode_result out;
    assert(!unsetenv("G01_Q4_REPLAY"));
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_OK);
    assert(s.calls == 1 && s.forced == 0 && s.reads == 0);
    assert(!setenv("G01_Q4_REPLAY", "bad", 1));
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_INVALID);
    assert(!setenv("G01_Q4_REPLAY", "score", 1));
    for (fault = 1; fault <= 5; ++fault) {
        s = (struct lie_sequence){0};
        lie_status expected = fault == 3 || fault == 4 ? LIE_CANCELLED : LIE_BACKEND_FAILED;
        assert(__wrap_lie_sequence_decode(&s, &out, NULL) == expected);
    }
    fault = 0;
    s = (struct lie_sequence){0};
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_OK);
    assert(!setenv("G01_Q4_REPLAY", "fixed", 1));
    for (int i = 1; i < OUTPUT; ++i)
        assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_OK && out.token == targets[i]);
    assert(s.reads == 1 && s.forced == OUTPUT && s.calls == OUTPUT);
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_INVALID);
    return 0;
}
