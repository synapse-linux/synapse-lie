/* SPDX-License-Identifier: MIT */
/* Inspect row zero at completed frontiers, outside the AR device work.
 * This is a private qualification link. Never report timings from it. */
#include "lie/inference.h"
#include "lie/state.h"
#include <inttypes.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>

static void check(bool valid) {
    if (!valid) {
        fputs("Point state transfer failed\n", stderr);
        abort();
    }
}

static void inspect(lie_sequence *seq, unsigned users, uint32_t pos) {
    lie_state_layout layout = {0};
    lie_error error = {0};
    uint64_t bytes = 0;
    check(lie_sequence_state_describe(seq, NULL, &layout, &error) == LIE_OK);
    check(layout.token_count == pos && layout.context_tokens == 4096 &&
          lie_state_validate(&layout, &bytes) && bytes && bytes <= (UINT64_C(512) << 20));
    unsigned char *data = malloc((size_t)bytes);
    check(data && lie_sequence_state_read(seq, &layout, data, (size_t)bytes, &error) == LIE_OK);
    fprintf(stderr, "UD_STATE %u %u %u %" PRIu64 "\n", users, pos, layout.section_count, bytes);
    for (unsigned i = 0; i < layout.section_count; ++i) {
        const lie_state_section *s = &layout.sections[i];
        unsigned char digest[32];
        unsigned len = 0;
        check(EVP_Digest(data + s->offset, s->bytes, digest, &len, EVP_sha256(), NULL) && len == 32);
        char hex[65];
        for (unsigned b = 0; b < 32; ++b) snprintf(hex + b*2, 3, "%02x", digest[b]);
        fprintf(stderr, "UD_BLOCK %u %u %u %u %u %u %u %" PRIu64 " %" PRIu64 " %" PRIu64
                        " %" PRIu64 " %" PRIu64 " %s\n", users, pos, i, s->role, s->layer,
                        s->dtype, s->rank, s->shape[0], s->shape[1], s->shape[2], s->shape[3],
                        s->bytes, hex);
    }
    free(data);
}

extern lie_status __real_lie_inference_prepare(lie_inference_row *, size_t, unsigned,
                                               lie_inference_batch *, lie_error *);
lie_status __wrap_lie_inference_prepare(lie_inference_row *rows, size_t count, unsigned users,
                                       lie_inference_batch *batch, lie_error *error) {
    check(rows && count == users && (users == 1 || users == 8));
    uint32_t pos = rows[0].position;
    if (pos == 2048 || pos == 2049 || pos == 2079 || pos == 2080)
        inspect(rows[0].sequence, users, pos);
    return __real_lie_inference_prepare(rows, count, users, batch, error);
}
