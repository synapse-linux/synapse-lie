/* SPDX-License-Identifier: MIT */
/* Private C1 AR benchmark only. No link targets in the distributed client. */
#include "lie/executor.h"
#include "artifact_sha256.h"
#include "targets.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = 248320, PREFIX = 10240, OUTPUT = 128 };
_Static_assert(sizeof(targets) / sizeof(*targets) == OUTPUT, "physical continuation length");

static int observe(lie_sequence *s, unsigned index, int32_t target, lie_error *e) {
    float *scores = malloc(VOCAB * sizeof(*scores));
    if (!scores) return 0;
    size_t count = 0;
    int valid = 0;
    if (lie_sequence_logits(s, scores, VOCAB, &count, e) != LIE_OK || count != VOCAB) goto done;
    unsigned best = 0;
    for (unsigned j = 0; j < VOCAB; ++j) {
        if (!isfinite(scores[j])) goto done;
        if (scores[j] > scores[best]) best = j;
    }
    double sum = 0;
    for (unsigned j = 0; j < VOCAB; ++j) sum += exp((double)scores[j] - scores[best]);
    double loss = ((double)scores[best] - scores[target]) + log(sum);
    if (!isfinite(loss) || loss < 0) goto done;
    lie_artifact_sha256 h;
    char hash[65];
    lie_artifact_sha256_init(&h);
    lie_artifact_sha256_update(&h, scores, count * sizeof(*scores));
    lie_artifact_sha256_finish(&h, hash);
    valid = fprintf(stderr, "G01_LOSS [%u,%d,%u,%.17g,%.17g,%.17g,%.17g,\"%s\"]\n",
                    PREFIX + index, target, best, (double)scores[target], (double)scores[best],
                    sum, loss, hash) > 0;
done:
    free(scores);
    return valid;
}

lie_status __real_lie_sequence_decode(lie_sequence *, lie_decode_result *, lie_error *);

lie_status __wrap_lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    /* Exactly one fresh request per process on a single C1 owner. */
    static _Thread_local unsigned index;
    const char *mode = getenv("G01_Q4_REPLAY");
    if (!mode) return __real_lie_sequence_decode(s, out, e);
    if (!s || !out || index >= OUTPUT) return LIE_INVALID;
    int32_t id = targets[index];
    if (id < 0 || id >= VOCAB) return LIE_INVALID;
    if (!strcmp(mode, "score")) {
        /* Sampling logits after forcing would have a point mass at id. Read
         * raw target logits before setting any pending token instead. */
        if (!observe(s, index, id, e)) return LIE_BACKEND_FAILED;
    } else if (strcmp(mode, "fixed")) return LIE_INVALID;
    lie_status status = lie_sequence_force_next_token(s, id, e);
    if (status != LIE_OK) return status;
    status = __real_lie_sequence_decode(s, out, e);
    if (status != LIE_OK) return status;
    if (out->token != id || out->emitted != 1 || out->stop ||
        out->position != PREFIX + index + 1) return LIE_BACKEND_FAILED;
    if (++index == OUTPUT && fprintf(stderr, "G01_FORCED %s %u %u\n", mode, PREFIX, index) < 0)
        return LIE_BACKEND_FAILED;
    return LIE_OK;
}
