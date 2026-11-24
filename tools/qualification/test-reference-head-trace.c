/* SPDX-License-Identifier: MIT */
/* Synthetic host buffers standing in for ggml reads. No graph is evaluated. */
#include "reference_head_trace.h"
#include <assert.h>
#include <math.h>
#include <string.h>

static char device, host;
static size_t copies;
static float source[LIE_QUAL_HEAD_WIDTH * LIE_QUAL_HEAD_STREAMS];

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return buffer == (void *)&host;
}
size_t ggml_nbytes(const struct ggml_tensor *tensor) {
    return (size_t)tensor->ne[1] * tensor->nb[1];
}
void ggml_backend_tensor_get(const struct ggml_tensor *tensor, void *dest, size_t off, size_t size) {
    assert(off == 0 && size == ggml_nbytes(tensor));
    memcpy(dest, tensor->data, size);
    ++copies;
}

static struct ggml_tensor node(const char *name, int streams) {
    struct ggml_tensor t = {.type=GGML_TYPE_F32, .ne={LIE_QUAL_HEAD_WIDTH, streams, 1, 1},
        .nb={sizeof(float), sizeof(float)*LIE_QUAL_HEAD_WIDTH}, .data=source,
        .buffer=(void *)&device};
    strcpy(t.name, name);
    return t;
}
int main(void) {
    struct ggml_tensor residual = node("l_last-47", 4), mixed = node("result_norm", 1);
    struct ggml_tensor other = node("l_last-46", 4);
    lie_qual_reference_head_trace t = {0};
    source[10000] = 19;
    assert(!lie_qual_reference_head_callback(&residual, true, &t));
    t.active = true;
    assert(!lie_qual_reference_head_callback(&other, true, &t));
    assert(lie_qual_reference_head_callback(&residual, true, &t) && copies == 0);
    assert(lie_qual_reference_head_callback(&residual, false, &t) && t.residual[10000] == 19);
    source[3] = -8;
    assert(lie_qual_reference_head_callback(&mixed, true, &t) && copies == 1);
    assert(lie_qual_reference_head_callback(&mixed, false, &t) && t.mixed[3] == -8);
    assert(t.rows == 2 && !t.failed && copies == 2);
    float logits[LIE_QUAL_HEAD_WIDTH];
    for (size_t i = 0; i < LIE_QUAL_HEAD_WIDTH; ++i) logits[i] = (float)i;
    assert(lie_qual_reference_head_independent(&t, logits, LIE_QUAL_HEAD_WIDTH));
    assert(!lie_qual_reference_head_independent(&t, logits, LIE_QUAL_HEAD_WIDTH - 1));
    for (size_t s = 0; s < LIE_QUAL_HEAD_STREAMS; ++s) {
        lie_qual_reference_head_trace overlap = t;
        memcpy(overlap.residual + s * LIE_QUAL_HEAD_WIDTH, logits, sizeof(logits));
        assert(!lie_qual_reference_head_independent(&overlap, logits, LIE_QUAL_HEAD_WIDTH));
    }
    lie_qual_reference_head_trace mixed_overlap = t;
    memcpy(mixed_overlap.mixed, logits, sizeof(logits));
    assert(!lie_qual_reference_head_independent(&mixed_overlap, logits, LIE_QUAL_HEAD_WIDTH));
    assert(!lie_qual_reference_head_callback(&mixed, false, &t) && t.failed);

    t = (lie_qual_reference_head_trace){.active=true};
    assert(!lie_qual_reference_head_callback(&mixed, true, &t) && t.failed);
    t = (lie_qual_reference_head_trace){.active=true};
    residual.buffer = (void *)&host;
    assert(!lie_qual_reference_head_callback(&residual, false, &t) && t.failed && copies == 2);
    residual.buffer = (void *)&device;
    residual.ne[2] = 2048;
    t = (lie_qual_reference_head_trace){.active=true};
    assert(!lie_qual_reference_head_callback(&residual, true, &t) && t.failed);
    residual.ne[2] = 1;
    t = (lie_qual_reference_head_trace){.active=true};
    source[99] = NAN;
    assert(!lie_qual_reference_head_callback(&residual, false, &t) && t.failed && t.rows == 0);
    return 0;
}
