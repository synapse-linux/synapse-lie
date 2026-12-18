/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include "matched.c"

struct lie_sequence { int32_t pending; unsigned step, fault; };

lie_status lie_sequence_logits(lie_sequence *s, float *x, size_t cap, size_t *n, lie_error *e) {
    (void)e;
    assert(cap == VOCAB && s->pending == -1);
    memset(x, 0, cap*sizeof(*x));
    x[11] = s->fault == 1 ? NAN : 34.5330810546875f;
    *n = s->fault == 2 ? cap-1 : cap;
    return LIE_OK;
}

lie_status lie_sequence_force_next_token(lie_sequence *s, int32_t token, lie_error *e) {
    (void)e;
    assert(s->pending == -1);
    if (s->fault == 3) return LIE_CANCELLED;
    assert(token == reference[s->step/SHORT][s->step%SHORT]);
    s->pending = token;
    return LIE_OK;
}

lie_status __real_lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    (void)e;
    if (s->fault == 4) return LIE_CANCELLED;
    *out = (lie_decode_result){s->pending, 1, 0, (s->step/SHORT+1)*STRIDE + s->step%SHORT+1};
    if (s->fault == 5) ++out->position;
    ++s->step;
    s->pending = -1;
    return LIE_OK;
}

int main(void) {
    struct lie_sequence s = {.pending=-1};
    lie_decode_result out;
    assert(!setenv("G01_TRAJECTORY", "invalid", 1));
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_INVALID);
    assert(!setenv("G01_TRAJECTORY", "reference", 1));
    for (unsigned i = 1; i <= 5; i++) {
        s = (struct lie_sequence){.pending=-1, .fault=i};
        lie_status want = (i == 3 || i == 4) ? LIE_CANCELLED : LIE_BACKEND_FAILED;
        assert(__wrap_lie_sequence_decode(&s, &out, NULL) == want);
    }
    s = (struct lie_sequence){.pending=-1};
    for (int i = 0; i < POINTS*SHORT; ++i)
        assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_OK);
    assert(__wrap_lie_sequence_decode(&s, &out, NULL) == LIE_INVALID);
    return 0;
}
