/* SPDX-License-Identifier: MIT */
#include "reference_gdn_boundary.h"
#include "sqlite_gdn_frontier.h"
#undef NDEBUG
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static char device_buffer, host_buffer;
static unsigned reads;
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b == (void *)&host_buffer; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) {
    assert(b == (void *)&device_buffer);
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t offset, size_t bytes) {
    assert(!offset && bytes == (size_t)t->ne[0] * sizeof(float));
    memcpy(out, t->data, bytes);
    ++reads;
}

static void check_cache(bool state) {
    size_t n = state ? GDN46_STATE_VALUES : GDN46_CONV_VALUES;
    float *v = malloc(n * sizeof(float));
    assert(v);
    for (size_t i = 0; i < n; ++i) v[i] = (float)i;
    struct ggml_tensor root = {.type=GGML_TYPE_F32, .ne={(int64_t)n,1,1,1},
        .nb={sizeof(float),n*sizeof(float)}, .buffer=(void *)&device_buffer, .data=v};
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
    if (state) strcpy(src.name, "new_state-46");
    lie_qual_gdn_boundary boundary = {0};
    bool selected = false;
    reads = 0;
    struct ggml_tensor extra = t, extra_dst = dst, extra_src = src;
    extra.src[0] = &extra_src;
    extra.src[1] = &extra_dst;
    extra_src.op = GGML_OP_GET_ROWS;
    extra.ne[1] = extra_dst.ne[1] = extra_src.ne[1] = 0;
    assert(lie_qual_observe_gdn_boundary(&boundary, &extra, true, &selected) && !selected);
    src.ne[2]++;
    assert(!lie_qual_observe_gdn_boundary(&boundary, &t, true, &selected));
    src.ne[2]--;
    t.view_offs = sizeof(float);
    assert(!lie_qual_observe_gdn_boundary(&boundary, &t, true, &selected));
    t.view_offs = 0;
    root.ne[1] = 2;
    assert(!lie_qual_observe_gdn_boundary(&boundary, &t, true, &selected));
    root.ne[1] = 1;
    root.buffer = (void *)&host_buffer;
    assert(!lie_qual_observe_gdn_boundary(&boundary, &t, false, &selected));
    root.buffer = (void *)&device_buffer;
    assert(lie_qual_observe_gdn_boundary(&boundary, &t, true, &selected) && selected);
    assert(!reads && !boundary.conv && !boundary.state);
    assert(lie_qual_observe_gdn_boundary(&boundary, &t, false, &selected) && selected);
    float *captured = state ? boundary.state : boundary.conv;
    assert(reads == 1 && captured && !memcmp(captured, v, n * sizeof(float)));
    assert(!lie_qual_observe_gdn_boundary(&boundary, &t, false, &selected) && reads == 1);
    assert(!(boundary.state && boundary.conv));
    free(captured);
    free(v);
}

int main(void) {
    assert(lie_qual_sqlite_gdn_batch(5175, 1080));
    assert(!lie_qual_sqlite_gdn_batch(5175, 1));
    assert(!lie_qual_sqlite_gdn_batch(5175, 1079));
    assert(!lie_qual_sqlite_gdn_batch(5174, 1080));
    assert(lie_qual_sqlite_gdn_batch(5176, 1));
    assert(lie_qual_sqlite_gdn_batch(5239, 1));
    assert(lie_qual_sqlite_gdn_batch(5366, 1));
    assert(lie_qual_sqlite_gdn_batch(5367, 1));
    assert(!lie_qual_sqlite_gdn_batch(5239, 64));
    assert(!lie_qual_sqlite_gdn_batch(5368, 1));
    assert(!lie_qual_sqlite_gdn_batch(UINT64_MAX, 1));
    assert(!lie_qual_sqlite_gdn_case(5175, 1));
    check_cache(false);
    check_cache(true);
    return 0;
}
