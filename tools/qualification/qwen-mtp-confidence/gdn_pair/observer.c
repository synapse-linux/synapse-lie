/* SPDX-License-Identifier: MIT */
/* Qualification-only GNU ld wrappers. Correlate post-call state to the
 * scheduler's monotonic intervals. Never use this build for timing. */
#define _POSIX_C_SOURCE 200809L
#include "lie/inference.h"
#include "lie/qwen_gdn_pair.h"
#include "core_clock.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>

/* A slot identifies storage within this process. A retired session's
 * address can be reused. No client data or address goes into the log. */
static uintptr_t slots[64];
static uint64_t serial;

static void record(const char *op, const lie_qwen_gdn_pair *pair,
                   lie_qwen_gdn_pair before, size_t arg, bool ok) {
    int saved = errno;
    flockfile(stderr);
    uint64_t ns = 0;
    if (!lie_core_monotonic_ns(&ns)) ns = 0;
    size_t slot = 0;
    if (pair) {
        for (size_t i = 0; i < sizeof(slots) / sizeof(*slots); ++i) {
            if (!slots[i] || slots[i] == (uintptr_t)pair) {
                slots[i] = (uintptr_t)pair;
                slot = i + 1;
                break;
            }
        }
    }
    fprintf(stderr, "G01_GDN %" PRIu64 " %" PRIu64 " %s %zu %u %u %zu %u %u %u\n",
            ++serial, ns, op, slot, (unsigned)before.pending, (unsigned)before.issued,
            arg, pair ? (unsigned)pair->pending : 0u,
            pair ? (unsigned)pair->issued : 0u, (unsigned)ok);
    funlockfile(stderr);
    errno = saved;
}

bool __real_lie_qwen_gdn_pair_begin(lie_qwen_gdn_pair *, const lie_qwen_linear_state *, size_t);
bool __real_lie_qwen_gdn_pair_finish(lie_qwen_gdn_pair *, uint32_t);
bool __real_lie_qwen_gdn_pair_flush(lie_qwen_gdn_pair *, const lie_qwen_linear_state *,
                                    size_t, void *, lie_qwen_gdn_apply, lie_qwen_restore_wait);
lie_status __real_lie_inference_run(lie_inference_batch *, lie_error *);

bool __wrap_lie_qwen_gdn_pair_begin(lie_qwen_gdn_pair *pair,
                                    const lie_qwen_linear_state *layers, size_t count) {
    const lie_qwen_gdn_pair before = pair ? *pair : (lie_qwen_gdn_pair){0};
    bool ok = __real_lie_qwen_gdn_pair_begin(pair, layers, count);
    record("begin", pair, before, count, ok);
    return ok;
}

bool __wrap_lie_qwen_gdn_pair_finish(lie_qwen_gdn_pair *pair, uint32_t keep) {
    const lie_qwen_gdn_pair before = pair ? *pair : (lie_qwen_gdn_pair){0};
    bool ok = __real_lie_qwen_gdn_pair_finish(pair, keep);
    record("finish", pair, before, keep, ok);
    return ok;
}

bool __wrap_lie_qwen_gdn_pair_flush(lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layers,
                                    size_t count, void *ctx, lie_qwen_gdn_apply apply,
                                    lie_qwen_restore_wait wait) {
    const lie_qwen_gdn_pair before = pair ? *pair : (lie_qwen_gdn_pair){0};
    bool ok = __real_lie_qwen_gdn_pair_flush(pair, layers, count, ctx, apply, wait);
    record("flush", pair, before, count, ok);
    return ok;
}

lie_status __wrap_lie_inference_run(lie_inference_batch *batch, lie_error *error) {
    size_t width = batch ? batch->selected : 0;
    lie_status status = __real_lie_inference_run(batch, error);
    record("decode", NULL, (lie_qwen_gdn_pair){0}, width, status == LIE_OK);
    return status;
}
