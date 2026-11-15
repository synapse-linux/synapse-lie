/* SPDX-License-Identifier: MIT */
#include "reference_blas_forward.h"
#include <limits.h>

static int32_t fail(lie_qual_reference_blas_forward *s) {
    if (s) s->failed = true;
    return 1;
}

int32_t lie_qual_reference_blas_forward_once(lie_qual_reference_blas_forward *s,
        bool first, lie_qual_reference_forward_fn forward, void *context) {
    if (!s || !forward || s->busy || s->failed || s->calls == UINT32_MAX)
        return fail(s);
    if (first != (s->calls == 0) || (first && s->first_seen))
        return fail(s);
    if (first) {
        s->first_seen = true;
        if (!lie_qual_hc_blas_begin()) return fail(s);
    }
    ++s->calls;
    s->busy = true;
    const int32_t actual = forward(context);
    s->busy = false;
    if (first) {
        s->first_forward_exit = actual;
        if (actual != 0 || s->failed) {
            lie_qual_hc_blas_cancel();
            s->failed = true;
            return actual != 0 ? actual : 1;
        }
        if (!lie_qual_hc_blas_finish(&s->note)) {
            lie_qual_hc_blas_cancel();
            return fail(s);
        }
        s->complete = true;
    } else if (actual != 0 || s->failed) {
        s->failed = true;
        return actual != 0 ? actual : 1;
    }
    return actual;
}
