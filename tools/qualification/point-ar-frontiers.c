/* SPDX-License-Identifier: MIT */
/* Private linker probe for the Point UD fixed C1 then C8 AR comparison.
 * Read completed host logits before the next step. No resampling, device
 * calls, graph mutation or writes to the original sequence. Exclude clocks. */
#include "lie/inference.h"
#include "lie/qwen_session_control.h"
#include <math.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PREFIX = 2048, OUTPUT = 128, LAST_SHARED = 52, WIDTH = 8 };
static struct {
    unsigned calls, vocab, singles, plans, completions;
    float *control, *row, *peer;
} probe;

static void require(bool ok) {
    if (!ok) {
        fprintf(stderr, "Point AR diagnostic mismatch at call %u\n", probe.calls);
        abort();
    }
}

extern lie_status __real_lie_qwen_session_decode(lie_qwen_session_host *,
    const lie_qwen_session_decode_operations *, void *, lie_error *);
lie_status __wrap_lie_qwen_session_decode(lie_qwen_session_host *s,
    const lie_qwen_session_decode_operations *ops, void *ctx, lie_error *error) {
    lie_status status = __real_lie_qwen_session_decode(s, ops, ctx, error);
    if (status == LIE_OK) ++probe.singles;
    return status;
}

extern bool __real_lie_qwen_batch_forward_plan(const lie_qwen_batch_forward_row *,
    size_t, lie_qwen_batch_forward_position *, uint32_t *, size_t *);
bool __wrap_lie_qwen_batch_forward_plan(const lie_qwen_batch_forward_row *r,
    size_t n, lie_qwen_batch_forward_position *pos, uint32_t *total, size_t *included) {
    if (!__real_lie_qwen_batch_forward_plan(r, n, pos, total, included)) return false;
    require(n == WIDTH && *total == WIDTH && *included == WIDTH);
    for (size_t i = 0; i < n; ++i)
        require(r[i].ready && r[i].tokens == 1 && pos[i].included && pos[i].offset == i);
    ++probe.plans;
    return true;
}

extern bool __real_lie_qwen_batch_complete(lie_qwen_batch_kind,
    const lie_qwen_batch_completion_row *, size_t,
    const lie_qwen_batch_completion_operations *, void *);
bool __wrap_lie_qwen_batch_complete(lie_qwen_batch_kind kind,
    const lie_qwen_batch_completion_row *r, size_t n,
    const lie_qwen_batch_completion_operations *ops, void *ctx) {
    require(kind == LIE_QWEN_BATCH_DECODE && n == WIDTH && probe.plans == probe.completions + 1);
    for (size_t i = 0; i < n; ++i) require(r[i].tokens == 1 && r[i].offset == i);
    if (!__real_lie_qwen_batch_complete(kind, r, n, ops, ctx)) return false;
    ++probe.completions;
    return true;
}

static void read_logits(lie_inference_batch *b, unsigned step) {
    size_t n = b->rows[0].vocab;
    if (!probe.calls) {
        require(n > 1 && n <= 524288);
        probe.vocab = (unsigned)n;
        probe.control = malloc((LAST_SHARED + 1) * n * sizeof(float));
        probe.row = malloc(n * sizeof(float));
        probe.peer = malloc(n * sizeof(float));
        require(probe.control && probe.row && probe.peer);
    }
    require(n == probe.vocab);
    for (size_t i = 0; i < b->count; ++i) {
        lie_inference_row *r = b->rows + i;
        require(r->selected && r->reserved && r->vocab == n && r->step_tokens <= 1 &&
                r->position == PREFIX + step && r->context == 4096);
        lie_error err = {0};
        size_t used = 0;
        require(lie_sequence_logits(r->sequence, i ? probe.peer : probe.row,
                                   n, &used, &err) == LIE_OK && used == n);
        if (i) require(!memcmp(probe.row, probe.peer, n * sizeof(float)));
    }
    if (b->count == 1)
        memcpy(probe.control + step * n, probe.row, n * sizeof(float));
}

static void report(unsigned width, unsigned step, int token) {
    unsigned n = probe.vocab, best = 0, second = 1, changed = 0;
    const float *c1 = probe.control + step * n, *v = probe.row;
    if (v[1] > v[0]) { best = 1; second = 0; }
    double squares = 0, peak = 0;
    for (unsigned i = 0; i < n; ++i) {
        require(isfinite(v[i]));
        double delta = (double)v[i] - c1[i];
        if (delta != 0) ++changed;
        squares += delta * delta;
        if (fabs(delta) > peak) peak = fabs(delta);
        if (i < 2) continue;
        if (v[i] > v[best]) { second = best; best = i; }
        else if (v[i] > v[second]) second = i;
    }
    unsigned char digest[32];
    unsigned bytes = 0;
    require(EVP_Digest(v, n * sizeof(float), digest, &bytes, EVP_sha256(), NULL) && bytes == 32);
    char hex[65];
    for (unsigned i = 0; i < 32; ++i) snprintf(hex + 2*i, 3, "%02x", digest[i]);
    fprintf(stderr, "POINT_AR %u %u %u %s %d %u %.9g %u %.9g %u %.12g %.12g\n",
            width, step, n, hex, token, best, v[best], second, v[second], changed,
            peak, sqrt(squares / n));
}

extern lie_status __real_lie_inference_run(lie_inference_batch *, lie_error *);
lie_status __wrap_lie_inference_run(lie_inference_batch *b, lie_error *error) {
    unsigned width = probe.calls < OUTPUT ? 1 : WIDTH, step = probe.calls % OUTPUT;
    require(probe.calls < 2 * OUTPUT && b->count == width && b->selected == width);
    if (step <= LAST_SHARED) read_logits(b, step);
    lie_status status = __real_lie_inference_run(b, error);
    if (status != LIE_OK) return status;
    ++probe.calls;
    require(probe.singles == (width == 1 ? step + 1 : OUTPUT));
    require(probe.plans == (width == 1 ? 0 : step + 1) && probe.plans == probe.completions);
    int token = b->rows[0].outcome.result.token;
    for (unsigned i = 0; i < width; ++i) {
        const lie_decode_outcome *out = &b->rows[i].outcome;
        require(out->status == LIE_OK && out->result.emitted == 1 &&
                out->result.token == token && out->result.position == PREFIX + step + 1);
    }
    if (step <= LAST_SHARED) report(width, step, token);
    if (step + 1 == OUTPUT) {
        fprintf(stderr, "POINT_DONE %u %u %u %u\n", width, probe.singles, probe.plans, probe.completions);
        if (width == WIDTH) {
            free(probe.control);
            free(probe.row);
            free(probe.peer);
        }
    }
    return status;
}
