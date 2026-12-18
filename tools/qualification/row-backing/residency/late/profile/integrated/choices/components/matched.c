/* SPDX-License-Identifier: MIT */
/* Link only into the private AR diagnostic. Measure raw scores before
 * feeding the same physical ID to every arm, never after forcing it. */
#include "lie/executor.h"
#include <math.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = 248320, STRIDE = 2048, POINTS = 9, SHORT = 7, LONG = 128 };
#include "matched_ids.h"

static int score(lie_sequence *s, unsigned prefix, unsigned offset, int32_t target, lie_error *e) {
    float *x = malloc(VOCAB * sizeof(*x));
    if (!x) return 0;
    int valid = 0;
    size_t n = 0;
    if (lie_sequence_logits(s, x, VOCAB, &n, e) != LIE_OK || n != VOCAB) goto done;
    uint32_t best = 0;
    for (uint32_t j = 0; j < VOCAB; ++j) {
        if (!isfinite(x[j])) goto done;
        if (x[j] > x[best]) best = j;
    }
    double z = 0;
    for (unsigned j = 0; j < VOCAB; ++j)
        z += exp((double)x[j] - x[best]);
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned bytes = 0;
    if (!EVP_Digest(x, VOCAB * sizeof(*x), hash, &bytes, EVP_sha256(), NULL) || bytes != 32)
        goto done;
    char hex[65];
    for (unsigned j = 0; j < bytes; ++j)
        snprintf(hex + 2*j, 3, "%02x", (unsigned)hash[j]);
    valid = fprintf(stderr, "G01_MATCH [%u,%u,%d,%u,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,\"%s\"]\n",
                    prefix, offset, target, best, x[target], x[best], z, x[11], x[1789],
                    x[248068], hex) > 0;
done:
    free(x);
    return valid;
}

extern lie_status __real_lie_sequence_decode(lie_sequence *, lie_decode_result *, lie_error *);
lie_status __wrap_lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    /* Exactly one sequential walk per process. Changes of owner fail position checks. */
    static _Thread_local unsigned count;
    const char *path = getenv("G01_TRAJECTORY");
    if (!s || !out || !path) return LIE_INVALID;
    const unsigned steps = !strcmp(path, "corpus") ? LONG : !strcmp(path, "reference") ? SHORT : 0;
    if (!steps || count >= POINTS * steps) return LIE_INVALID;
    unsigned i = count / steps, j = count % steps, prefix = (i+1)*STRIDE;
    int32_t id = steps == SHORT ? reference[i][j] : corpus[i][j];
    if (id < 0 || id >= VOCAB) return LIE_INVALID;
    if (!score(s, prefix, j, id, e)) return LIE_BACKEND_FAILED;
    lie_status status = lie_sequence_force_next_token(s, id, e);
    if (status != LIE_OK) return status;
    status = __real_lie_sequence_decode(s, out, e);
    if (status != LIE_OK) return status;
    if (out->token != id || out->emitted != 1 || out->stop || out->position != prefix+j+1)
        return LIE_BACKEND_FAILED;
    ++count;
    return LIE_OK;
}

_Static_assert(_Generic(&__wrap_lie_sequence_decode, __typeof__(&lie_sequence_decode): 1, default: 0),
               "decode signature changed");
