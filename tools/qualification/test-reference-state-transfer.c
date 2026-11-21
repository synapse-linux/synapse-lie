/* SPDX-License-Identifier: MIT */
#include "reference-state-transfer.c"
#undef NDEBUG
#include <assert.h>

static char device;
static bool drop_write;
static unsigned reads, writes, delegated;
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b != (void *)&device; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) {
    assert(b == (void *)&device);
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t off, size_t bytes) {
    assert(!off && bytes == (size_t)t->ne[0] * sizeof(float));
    ++reads;
    memcpy(out, t->data, bytes);
}
void ggml_backend_tensor_set(struct ggml_tensor *t, const void *src, size_t off, size_t bytes) {
    assert(!off && bytes == (size_t)t->ne[0] * sizeof(float));
    ++writes;
    if (!drop_write) memcpy(t->data, src, bytes);
}
int __real_main(int argc, char **argv) { (void)argv; return argc == 4 ? 0 : 9; }
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *p) {
    (void)t; (void)p; ++delegated; return !ask;
}
bool __real_lie_qual_reference_trace_batch(lie_qual_reference_trace *t, uint64_t start, uint64_t count) {
    t->batch_rows = count;
    t->active = start + count - 1 == t->sink->geometry.position;
    return true;
}

enum trial { VALID, WRONG_EXPECTATION, LOST_WRITE, DUPLICATE };
static void exercise(bool state, enum trial test) {
    memset(&transfer, 0, sizeof transfer);
    reads = writes = delegated = 0;
    drop_write = test == LOST_WRITE;
    const size_t n = state ? GDN46_STATE_VALUES : GDN46_CONV_VALUES;
    float *data = calloc(n, sizeof *data), *expected = calloc(n, sizeof *expected);
    float *replacement = calloc(n, sizeof *replacement);
    assert(data && expected && replacement);
    replacement[n-1] = 1.0f;
    expected[0] = test == WRONG_EXPECTATION ? 2.0f : 0.0f;
    struct ggml_tensor root = {.type=GGML_TYPE_F32, .ne={(int64_t)n,1,1,1},
        .nb={sizeof(float),n*sizeof(float)}, .buffer=(void *)&device, .data=data};
    strcpy(root.name, state ? "cache_s_l46" : "cache_r_l46");
    struct ggml_tensor dst = root, t = root;
    struct ggml_tensor src = {.type=GGML_TYPE_F32,
        .ne={state ? 128 : 3, state ? 128 : 10240, state ? 48 : 1, 1}};
    dst.op = GGML_OP_VIEW;
    dst.view_src = t.view_src = &root;
    t.op = GGML_OP_CPY;
    t.src[0] = &src;
    t.src[1] = &dst;
    src.op = state ? GGML_OP_VIEW : GGML_OP_CONT;
    if (state) strcpy(src.name,"new_state-46");
    struct payload *p = state ? &transfer.state : &transfer.conv;
    *p = (struct payload){.expected=expected, .replacement=replacement, .count=n};
    transfer.enabled = true;
    lie_qual_activation_trace sink = {.geometry={.position=LAST}};
    lie_qual_reference_trace trace = {.sink=&sink};
    assert(__wrap_lie_qual_reference_trace_batch(&trace, PREVIOUS-1, 1));
    assert(!__wrap_lie_qual_reference_trace_callback(&t, true, &trace) && delegated == 1);
    assert(__wrap_lie_qual_reference_trace_batch(&trace, PREVIOUS, 1));
    assert(__wrap_lie_qual_reference_trace_callback(&t, true, &trace));
    assert(!reads && !writes);
    bool ok = test == VALID || test == DUPLICATE;
    assert(__wrap_lie_qual_reference_trace_callback(&t, false, &trace) == ok);
    assert(p->applied == ok && transfer.failed == !ok);
    assert(writes == (test != WRONG_EXPECTATION) && reads == 1 + writes);
    if (ok) {
        assert(!memcmp(data,replacement,n*sizeof(float)));
        if (test == DUPLICATE)
            assert(!__wrap_lie_qual_reference_trace_callback(&t, false, &trace) && transfer.failed);
        assert(!__wrap_lie_qual_reference_trace_batch(&trace, LAST, 1));
        if (test == VALID) {
            (state ? &transfer.conv : &transfer.state)->applied = true;
            assert(__wrap_lie_qual_reference_trace_batch(&trace, LAST, 1));
            assert(__wrap_lie_qual_reference_trace_callback(&t, false, &trace) && delegated == 2);
        }
    }
    free(transfer.before.state); free(transfer.before.conv);
    free(data); free(expected); free(replacement);
}
int main(void) {
    for (int trial = VALID; trial <= DUPLICATE; ++trial) {
        exercise(false, trial);
        exercise(true, trial);
    }
    return 0;
}
