/* SPDX-License-Identifier: MIT */
/* Only synthetic arrays. The runtime wrappers are exercised with a fake device. */
#include "reference-gdn-row-transfer.c"
#include <assert.h>
#include <stdlib.h>

static char compute, host, weights;
static unsigned writes;
static bool bad_readback;

int __real_main(int argc, char **argv) { (void)argc; (void)argv; return 0; }
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b == (void *)&host; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) {
    return b == (void *)&weights ? GGML_BACKEND_BUFFER_USAGE_WEIGHTS : GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}
void ggml_backend_tensor_set(struct ggml_tensor *t, const void *bytes, size_t offset, size_t size) {
    assert(!offset && size == WIDTH*sizeof(float));
    memcpy(t->data, bytes, size);
    ++writes;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t offset, size_t size) {
    assert(!offset && size == WIDTH*sizeof(float));
    memcpy(out, t->data, size);
    if (bad_readback) ((float *)out)[0] += 1.0f;
}
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *opaque) {
    lie_qual_reference_trace *r = opaque;
    if (!r || r->failed) return false;
    if (!r->active) return !ask;
    if (!ask) memcpy(r->row, t->data, WIDTH*sizeof(float));
    return true;
}

int main(void) {
    float actual[WIDTH] = {1}, recorded[WIDTH];
    char path[]="/tmp/lie-gdn-row-XXXXXX";
    int fd=mkstemp(path);
    assert(fd>=0 && !read_row(path,recorded));
    assert(write(fd,actual,sizeof(actual))==(ssize_t)sizeof(actual));
    assert(read_row(path,recorded) && !memcmp(actual,recorded,sizeof(actual)));
    assert(write(fd,"x",1)==1 && !read_row(path,recorded));
    assert(!ftruncate(fd,sizeof(actual)));
    float invalid=NAN;
    assert(pwrite(fd,&invalid,sizeof(invalid),0)==(ssize_t)sizeof(invalid));
    assert(!read_row(path,recorded));
    assert(!close(fd) && !unlink(path));
    lie_qual_activation_trace sink = {.geometry.position=FOCUS_POSITION};
    lie_qual_reference_trace r = {.row=recorded,.row_bytes=sizeof(recorded),
                                  .sink=&sink,.active=true,.batch_rows=1};
    struct ggml_tensor t = {.type=GGML_TYPE_F32, .op=GGML_OP_MUL_MAT, .name="linear_attn_out-46",
                            .data=actual, .buffer=(void *)&compute, .ne={WIDTH,1,1,1}, .nb={sizeof(float)}};
    strcpy(transfer.name, t.name);
    transfer.expected[0] = 1;
    transfer.replacement[0] = 2;
    assert(__wrap_lie_qual_reference_trace_callback(&t,true,&r) && !writes);
    r.active = false;
    assert(__wrap_lie_qual_reference_trace_callback(&t,false,&r) && !writes);
    r.active = true;
    strcpy(t.name,"linear_attn_out-45");
    assert(__wrap_lie_qual_reference_trace_callback(&t,false,&r) && !writes);
    strcpy(t.name,transfer.name);
    for (unsigned bad=0;bad<10;++bad) {
        struct ggml_tensor other=t;
        switch (bad) {
        case 0: other.flags = GGML_TENSOR_FLAG_INPUT; break;
        case 1: other.flags = GGML_TENSOR_FLAG_PARAM; break;
        case 2: other.buffer = (void *)&host; break;
        case 3: other.buffer = (void *)&weights; break;
        case 4: other.view_src = &t; break;
        case 5: r.batch_rows = 2; break;
        case 6: sink.geometry.position--; break;
        case 7: other.op = GGML_OP_NONE; break;
        case 8: actual[0] = 3; break;
        case 9: other.ne[0]--; break;
        }
        assert(!__wrap_lie_qual_reference_trace_callback(&other,false,&r) && r.failed && !writes);
        actual[0]=1; r.failed=false; transfer.failed=false; r.batch_rows=1; sink.geometry.position=FOCUS_POSITION;
    }
    assert(__wrap_lie_qual_reference_trace_callback(&t,false,&r) && writes==1 && transfer.applied);
    assert(recorded[0]==1 && actual[0]==2);
    assert(!__wrap_lie_qual_reference_trace_callback(&t,false,&r) && writes==1);
    transfer.applied=false; transfer.failed=false; r.failed=false; actual[0]=1; bad_readback=true;
    assert(!__wrap_lie_qual_reference_trace_callback(&t,false,&r) && transfer.failed && !transfer.applied);
    return 0;
}
