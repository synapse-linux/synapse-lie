/* SPDX-License-Identifier: MIT */
/* Private extension to the same one-step observer. Build as one translation
 * unit so the activation scope stays thread-local. */
#include "point-ar-stages.c"
#include "lie/hip_qwen_moe_vector.h"
#include "lie/qwen_vector.h"
#include <math.h>

extern bool __real_lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *, const void *,
    const void *, const void *, const int32_t *, int32_t *, float *, void *);

static void compare_rows(const lie_qwen_moe_vector_shape *s, const void *input,
                         const float *out, void *stream) {
    enum { slots = 10, blocks = 128, bytes = LIE_QWEN_Q8_1_BLOCK_BYTES, elements = 25600 };
    struct snapshot {
        unsigned char packed[slots * blocks * bytes];
        float values[elements];
    };
    static struct snapshot first[2], current;
    struct snapshot *ref = &first[s->gated];
    unsigned rows = s->gated ? 1 : slots;
    unsigned count = s->m * slots;
    unsigned size = rows * s->input_stride * bytes;
    int capture = -1;
    check(s->input_stride >= s->k / 32 && s->input_stride <= blocks && count <= elements &&
          !hipStreamIsCapturing(stream, &capture) && !capture);
    check(!hipMemcpyDtoHAsync(current.packed, (void *)input, size, stream) &&
          !hipMemcpyDtoHAsync(current.values, (void *)out, count * sizeof(float), stream) &&
          !hipStreamSynchronize(stream));
    if (probe.active == 1) *ref = current;
    unsigned packed = 0, changed = 0;
    float peak = 0;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned b = 0; b < s->k / 32; ++b) {
            unsigned off = (r*s->input_stride + b) * bytes;
            if (memcmp(ref->packed + off, current.packed + off, bytes)) ++packed;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        check(isfinite(current.values[i]));
        float delta = fabsf(current.values[i] - ref->values[i]);
        if (delta > peak) peak = delta;
        if (delta != 0) ++changed;
    }
    const char *part = s->gated ? "gate" : "down";
    record(2, s->gated ? "gate_q8" : "down_q8", input, size, stream);
    record(2, part, out, count * sizeof(float), stream);
    fprintf(stderr, "PROJECTION %u %s %u %u %u %u %u %u %u %u %.9g\n", probe.active,
            part, s->storage_type, s->k, s->m, s->tokens, s->used, s->input_stride,
            packed, changed, (double)peak);
}

bool __wrap_lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *s, const void *w,
    const void *up, const void *input, const int32_t *ids, int32_t *groups, float *out,
    void *stream) {
    bool ok = __real_lie_hip_qwen_moe_vector(s, w, up, input, ids, groups, out, stream);
    if (ok && probe.active && probe.routes == 3 && probe.epilogues == 2) {
        check(s->gated ? (s->tokens == probe.active && s->used == 10 &&
                          s->k == 2560 && s->m == 640)
                       : (s->tokens == 10 * probe.active && s->used == 1 &&
                          s->k == 640 && s->m == 2560));
        compare_rows(s, input, out, stream);
    }
    return ok;
}
