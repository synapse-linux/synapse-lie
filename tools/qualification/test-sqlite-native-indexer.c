/* SPDX-License-Identifier: MIT */
#include "sqlite_native_indexer.h"
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime_api.h>
#include <assert.h>
#include <string.h>

extern __typeof__(lie_hip_qwen_attention_select) __wrap_lie_hip_qwen_attention_select;
static hipStreamCaptureStatus capture;
static bool ok, fail_write, fail_copy, fail_drain;
static unsigned forwards, drains, copies, writes;
static float query[4 * 128], scores[1342];
static uint16_t keys[1342 * 128];
static uint32_t mask[42], pos;
static uint32_t opaque_stream;
static void *stream = &opaque_stream;
static unsigned marker;

hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus *out) {
    assert((void *)s == stream);
    *out = capture;
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t s) {
    assert((void *)s == stream);
    ++drains;
    return fail_drain ? hipErrorInvalidValue : hipSuccess;
}
hipError_t hipMemcpyDtoH(void *to, hipDeviceptr_t from, size_t size) {
    const void *sources[] = {&pos, query, keys, scores, mask};
    const size_t sizes[] = {sizeof(pos), sizeof(query), sizeof(keys), sizeof(scores), sizeof(mask)};
    assert(copies < 5 && from == sources[copies] && size == sizes[copies]);
    ++copies;
    if (fail_copy && copies == 4) return hipErrorInvalidValue;
    memcpy(to, from, size);
    return hipSuccess;
}
bool __real_lie_hip_qwen_attention_select(const float *q, const void *k, uint32_t *m,
        float *s, uint32_t n, const uint32_t *p, uint32_t offset, uint32_t heads,
        uint32_t dim, uint32_t ratio, uint32_t budget, uint32_t words, uint32_t capacity,
        void *queue) {
    assert(q == query && k == keys && m == mask && s == scores && n == 1 && p == &pos);
    assert(offset == 0 && heads == 4 && dim == 128 && ratio == 4 && budget == 512);
    assert((words == 42 || words == 41) && capacity == 1342 && queue == stream);
    ++forwards;
    return ok;
}
static bool publish(void *ctx, const char *name, const void *data, size_t size) {
    const void *expected[] = {query, keys, scores, mask};
    const size_t sizes[] = {sizeof(query), sizeof(keys), sizeof(scores), sizeof(mask)};
    const char *names[] = {"qsa-query.f32", "qsa-pooled-keys.f16",
                          "qsa-block-scores.f32", "qsa-block-mask.u32"};
    assert(copies == 5 && ctx == &marker && writes < 4);
    assert(strcmp(names[writes], name) == 0 && sizes[writes] == size);
    assert(!memcmp(expected[writes], data, size));
    ++writes;
    return !fail_write;
}
static bool forward(unsigned words) {
    return __wrap_lie_hip_qwen_attention_select(query, keys, mask, scores, 1, &pos,
            0, 4, 128, 4, 512, words, 1342, stream);
}

int main(void) {
    enum { valid, missing, duplicate, wrong_layer, wrong_position, short_mask,
           capture_active, drain_error, copy_error, write_error, native_error, unfinished };
    for (unsigned i = valid; i <= unfinished; ++i) {
        lie_qual_activation_trace t = {.initialized = true,
                .geometry = {.layers = 48, .position = 5367}};
        pos = i == wrong_position ? 5366 : 5367;
        ok = i != native_error;
        capture = i == capture_active ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
        fail_drain = i == drain_error;
        fail_copy = i == copy_error;
        fail_write = i == write_error;
        copies = drains = writes = forwards = 0;
        query[511] = -7.5f; keys[1342 * 128 - 1] = 123; scores[1341] = 13.5f; mask[41] = 7;
        assert(forward(42) == ok && copies == 0);
        assert(lie_qual_sqlite_indexer_begin(&t, publish, &marker));
        assert(!lie_qual_sqlite_indexer_begin(&t, publish, &marker));
        assert(forward(42) == ok && copies == 0);
        t.rows = 94;
        if (i != wrong_layer) t.seen[46] = LIE_QUAL_ATTN | LIE_QUAL_FFN;
        if (i != missing) assert(forward(i == short_mask ? 41 : 42) == ok);
        if (i == duplicate) assert(forward(42) == ok);
        assert(forwards == 2u + (i != missing) + (i == duplicate));
        t.rows = 96;
        t.sealed = i != unfinished;
        assert(lie_qual_sqlite_indexer_end() == (i == valid));
        assert(!lie_qual_sqlite_indexer_end());
        if (i == valid || i == duplicate || i == unfinished)
            assert(writes == 4 && copies == 5 && drains == 1);
        else if (i == write_error) assert(writes == 1);
        else assert(!writes);
        if (i == wrong_position) assert(copies == 1);
        if (i == capture_active || i == native_error || i == short_mask)
            assert(copies == 0 && drains == 0);
    }
    return 0;
}
