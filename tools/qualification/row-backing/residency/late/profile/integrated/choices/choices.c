/* SPDX-License-Identifier: MIT */
/* Private C1 observer. Never link this into a timed or installed executable. */
#include "lie/core_sampling_observer.h"
#include "lie/qwen_moe_vector.h"
#include <inttypes.h>
#include <math.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CHUNK = 2048, GEN = 128, POINTS = 10, PREFIX = 7, VOCAB = 248320 };
/* First held-out physical ID for each late prefix where the corpus continues. */
static const uint32_t next_id[POINTS] = {0, 0, 0, 0, 378, 11, 2022, 213683, 11266, 0};
static unsigned count;
static bool invalid;

/* The normal host witness is linked under this name. Always delegate the
 * actual admission decision. An isolation arm can only narrow its scope. */
extern bool observed_chunk(uint32_t, uint32_t, uint32_t, bool);
bool __wrap_lie_qwen_q4_prefill_chunk_selected(uint32_t start, uint32_t n,
                                               uint32_t capacity, bool extended) {
    const char *only = getenv("G01_ONLY_LATE_CHUNK");
    if (only && start >= 4 * CHUNK) {
        bool chosen = (!strcmp(only, "5") && start == 4 * CHUNK) ||
                      (!strcmp(only, "6") && start == 5 * CHUNK);
        extended = extended && chosen;
    }
    return observed_chunk(start, n, capacity, extended);
}

static void observe(void *context, const lie_core_sampling_event *e) {
    (void)context;
    if (e->kind == LIE_CORE_SAMPLING_MISSED || e->status != LIE_OK)
        invalid = true;
    if (e->kind != LIE_CORE_SAMPLING_DECISION || invalid)
        return;
    unsigned point = count / GEN, j = count % GEN;
    const lie_sampling_observation *r = e->decision;
    if (point >= POINTS || e->position_before != (point + 1) * CHUNK + j ||
        e->forced || !r || r->kind != LIE_SAMPLING_OBSERVE_TARGET_DRAW ||
        r->logit_ids || !r->logits || r->logit_count != VOCAB || r->token >= VOCAB) {
        invalid = true;
        return;
    }
    ++count;
    if (j >= PREFIX)
        return;

    const float *x = r->logits;
    uint32_t best = 0, second = 1;
    if (x[1] > x[0]) { best = 1; second = 0; }
    for (uint32_t k = 0; k < VOCAB; k++) {
        if (!isfinite(x[k])) { invalid = true; return; }
        if (k < 2) continue;
        if (x[k] > x[best]) { second = best; best = k; }
        else if (x[k] > x[second]) second = k;
    }
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned bytes = 0;
    if (!EVP_Digest(x, VOCAB * sizeof(*x), hash, &bytes, EVP_sha256(), NULL) || bytes != 32) {
        invalid = true;
        return;
    }
    char hex[65];
    for (unsigned k = 0; k < bytes; ++k)
        snprintf(hex + 2*k, 3, "%02x", (unsigned)hash[k]);
    double total = 0;
    for (uint32_t k = 0; k < VOCAB; k++)
        total += exp((double)x[k] - x[best]);
    double log_z = (double)x[best] + log(total);
    /* Fixed columns cover the two choices at every archived divergence. */
    uint32_t target = !j ? next_id[point] : 0;
    if (fprintf(stderr, "G01_SCORE [%u,%u,%u,%u,%u,%.9g,%.9g,%.17g,"
                        "%.9g,%.9g,%.9g,%.9g,%u,%.9g,\"%s\"]\n",
                point, j, r->token, best, second, x[best], x[second], log_z,
                x[11], x[1789], x[248068], x[248046], target, target ? x[target] : 0, hex) < 0)
        invalid = true;
}

extern lie_core *__real_lie_core_create_prefill(const lie_core_options *,
    const lie_prefill_options *, const lie_steering_model_options *);
lie_core *__wrap_lie_core_create_prefill(const lie_core_options *options,
    const lie_prefill_options *prefill, const lie_steering_model_options *steering) {
    lie_core *core = __real_lie_core_create_prefill(options, prefill, steering);
    const lie_core_sampling_observer watch = {
        LIE_CORE_SAMPLING_OBSERVER_ABI, sizeof(watch), 4u*POINTS*GEN, observe, NULL
    };
    if (core && lie_core_sampling_observer_configure(core, &watch, NULL) != LIE_OK)
        invalid = true;
    return core;
}

extern void __real_lie_core_destroy(lie_core *);
void __wrap_lie_core_destroy(lie_core *core) {
    lie_core_sampling_info info = {
        .abi_version = LIE_CORE_SAMPLING_OBSERVER_ABI, .struct_bytes = sizeof(info)
    };
    bool ok = lie_core_sampling_observer_snapshot(core, &info, NULL) == LIE_OK;
    __real_lie_core_destroy(core);
    fprintf(stderr, "G01_COUNT [%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u]\n",
            count, info.scopes, info.missed_events, info.incomplete_scopes,
            (unsigned)(!ok || info.capture_failed || invalid));
}

#define CHECK_TYPE(name) _Static_assert(_Generic(&__wrap_##name, \
    __typeof__(&name): 1, default: 0), "incompatible " #name)
CHECK_TYPE(lie_core_create_prefill);
CHECK_TYPE(lie_core_destroy);
CHECK_TYPE(lie_qwen_q4_prefill_chunk_selected);
