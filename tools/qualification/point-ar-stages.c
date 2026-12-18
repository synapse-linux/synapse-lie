/* SPDX-License-Identifier: MIT */
/* Private Point AR ledger. Only step 31, first sequence. This reads live HIP
 * results, never computes a replacement forward. The eager probe must match
 * the ordinary dispatch through the entire score and output history. */
#include "lie/inference.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_token_ops.h"
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint32_t hipMemcpyDtoHAsync(void *, void *, size_t, void *);
extern uint32_t hipStreamSynchronize(void *);
extern uint32_t hipStreamIsCapturing(void *, int *);

static _Thread_local struct {
    unsigned solo, batch, active, combines, mixes, routes, epilogues, eager;
} probe;

static void check(bool valid) {
    if (!valid) {
        fputs("Unexpected Point AR inspection binding\n", stderr);
        abort();
    }
}

/* Select the existing eager diagnostic path only in the owner thread
 * during the observed call. Outside the context, so no tensor dump. */
extern char *__real_getenv(const char *);
char *__wrap_getenv(const char *name) {
    if (probe.active == 1 && !strcmp(name, "LIE_QWEN_MTP_TRACE_POS")) {
        ++probe.eager;
        return "4096";
    }
    return __real_getenv(name);
}

static void record(unsigned index, const char *part, const void *device,
                   size_t bytes, void *stream) {
    unsigned char host[10*2560*sizeof(float)], digest[32];
    int capture = -1;
    check(device && bytes && bytes <= sizeof(host) &&
          !hipStreamIsCapturing(stream, &capture) && !capture);
    check(!hipMemcpyDtoHAsync(host, (void *)device, bytes, stream) &&
          !hipStreamSynchronize(stream));
    unsigned len = 0;
    check(EVP_Digest(host, bytes, digest, &len, EVP_sha256(), NULL) && len == 32);
    char hex[65];
    for (unsigned i = 0; i < len; ++i) snprintf(hex + i*2, 3, "%02x", digest[i]);
    fprintf(stderr, "UD_STAGE %u %u %s %zu %s\n", probe.active, index, part, bytes, hex);
}

static void finish(void) {
    fprintf(stderr, "UD_BOUND %u %u %u %u %u %u\n", probe.active, probe.combines,
            probe.mixes, probe.routes, probe.epilogues, probe.eager);
    probe.active = probe.combines = probe.mixes = probe.routes = probe.epilogues = probe.eager = 0;
}

extern lie_status __real_lie_sequence_decode(lie_sequence *, lie_decode_result *, lie_error *);
lie_status __wrap_lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    if (probe.solo++ == 31) probe.active = 1;
    lie_status status = __real_lie_sequence_decode(s, out, e);
    if (probe.active) finish();
    return status;
}

extern lie_status __real_lie_sequences_decode(lie_sequence *const *, size_t, lie_decode_outcome *, lie_error *);
lie_status __wrap_lie_sequences_decode(lie_sequence *const *s, size_t n, lie_decode_outcome *out, lie_error *e) {
    check(n == 8);
    if (probe.batch++ == 31) probe.active = 8;
    lie_status status = __real_lie_sequences_decode(s, n, out, e);
    if (probe.active) finish();
    return status;
}

extern bool __real_lie_hip_qwen_hc_combine(float *, const float *, const float *, uint32_t,
    const float *, float *, uint32_t, uint32_t, uint32_t, float, void *, bool);
bool __wrap_lie_hip_qwen_hc_combine(float *res, const float *out, const float *inject,
    uint32_t parts, const float *gamma, float *xn, uint32_t n, uint32_t hidden,
    uint32_t streams, float eps, void *stream, bool decode) {
    if (probe.active && probe.combines < 8) {
        check(n == probe.active && hidden == 2560 && streams == 4);
        record(probe.combines, "res", res, hidden*streams*4, stream);
        record(probe.combines, "block", out, hidden*4, stream);
    }
    bool ok = __real_lie_hip_qwen_hc_combine(res, out, inject, parts, gamma, xn, n,
                                             hidden, streams, eps, stream, decode);
    if (probe.active && ok && probe.combines++ < 8)
        record(probe.combines-1, "combined", res, hidden*streams*4, stream);
    return ok;
}

static void mix(const float *xn, const float *output, unsigned n, unsigned hidden,
                unsigned streams, void *stream) {
    if (!probe.active || probe.mixes++ >= 8) return;
    check(n == probe.active && hidden == 2560 && streams == 4);
    record(probe.mixes-1, "norm", xn, hidden*streams*4, stream);
    record(probe.mixes-1, "mix", output, hidden*4, stream);
}

#define WRAP_MIX(name) \
    extern bool __real_##name(const float *, const float *, const float *, float *, float *, \
                              uint32_t, uint32_t, uint32_t, void *); \
    bool __wrap_##name(const float *xn, const float *gate, const float *weights, float *output, \
                       float *inject, uint32_t n, uint32_t hidden, uint32_t streams, void *stream) { \
        bool ok = __real_##name(xn, gate, weights, output, inject, n, hidden, streams, stream); \
        if (ok) mix(xn, output, n, hidden, streams, stream); \
        return ok; \
    }
WRAP_MIX(lie_hip_qwen_hc_mix)
WRAP_MIX(lie_hip_qwen_hc_mix_vec4)

extern bool __real_lie_hip_qwen_router(const float *, uint32_t, int32_t *, float *,
                                       uint32_t, uint32_t, uint32_t, void *);
bool __wrap_lie_hip_qwen_router(const float *logits, uint32_t stride, int32_t *ids,
    float *weights, uint32_t rows, uint32_t experts, uint32_t used, void *stream) {
    bool ok = __real_lie_hip_qwen_router(logits, stride, ids, weights, rows, experts, used, stream);
    if (ok && probe.active && probe.routes++ < 4) {
        check(rows == probe.active && experts == 512 && stride == 513 && used == 10);
        record(probe.routes-1, "router", logits, stride*4, stream);
        record(probe.routes-1, "ids", ids, used*4, stream);
        record(probe.routes-1, "weights", weights, used*4, stream);
    }
    return ok;
}

extern bool __real_lie_hip_qwen_moe_epilogue(lie_qwen_token_operation, const void *,
    const float *, const float *, const float *, uint32_t, float *, uint32_t,
    uint32_t, uint32_t, void *);
bool __wrap_lie_hip_qwen_moe_epilogue(lie_qwen_token_operation op, const void *experts,
    const float *weights, const float *shared, const float *gate, uint32_t stride, float *out,
    uint32_t rows, uint32_t used, uint32_t dim, void *stream) {
    if (probe.active && probe.epilogues++ < 4) {
        check(used == 10 && dim == 2560 && rows == probe.active);
        size_t bytes = op == LIE_QWEN_TOKEN_MOE_HALF ? 2 : 4;
        record(probe.epilogues-1, "experts", experts, used*dim*bytes, stream);
        record(probe.epilogues-1, "shared", shared, dim*4, stream);
    }
    return __real_lie_hip_qwen_moe_epilogue(op, experts, weights, shared, gate, stride,
                                           out, rows, used, dim, stream);
}
