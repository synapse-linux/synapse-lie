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
    assert(!offset && size == row_values()*sizeof(float));
    memcpy(t->data, bytes, size);
    ++writes;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t offset, size_t size) {
    assert(!offset && size == row_values()*sizeof(float));
    memcpy(out, t->data, size);
    if (bad_readback) ((float *)out)[0] += 1.0f;
}
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *opaque) {
    lie_qual_reference_trace *r = opaque;
    if (!r || r->failed) return false;
    if (!r->active) return !ask;
    if (!ask && r->row_bytes >= row_values()*sizeof(float))
        memcpy(r->row, t->data, row_values()*sizeof(float));
    return true;
}

static void test_residual(void) {
    float actual[WIDTH*STREAMS] = {0}, recorded[WIDTH*STREAMS];
    const size_t last = WIDTH*STREAMS-1;
    transfer.kind = POST_FFN_RESIDUAL;
    memset(transfer.expected, 0, sizeof(transfer.expected));
    memset(transfer.replacement, 0, sizeof(transfer.replacement));
    writes=0;
    bad_readback=false;
    actual[last]=transfer.expected[last]=1.0f;
    transfer.replacement[last]=3.0f;
    strcpy(transfer.name, "l_last-44");
    lie_qual_activation_trace sink = {.geometry.position=FOCUS_POSITION};
    lie_qual_reference_trace trace = {.row=recorded,.row_bytes=sizeof(recorded),
                                       .sink=&sink,.active=true,.batch_rows=1};
    struct ggml_tensor t = {.type=GGML_TYPE_F32,.op=GGML_OP_ADD,.name="l_last-44",
        .ne={WIDTH,STREAMS,1,1},.nb={sizeof(float),WIDTH*sizeof(float)},
        .buffer=(void *)&compute,.data=actual};
    for (unsigned i=0; i<7; ++i) {
        struct ggml_tensor candidate=t;
        transfer.failed=false;
        transfer.applied=false;
        trace.failed=false;
        trace.row_bytes=sizeof(recorded);
        actual[last]=1;
        switch (i) {
        case 0: candidate.ne[1]=1; break;
        case 1: candidate.nb[1]+=sizeof(float); break;
        case 2: candidate.op=GGML_OP_MUL_MAT; break;
        case 3: trace.row_bytes-=sizeof(float); break;
        case 4: actual[last]=0.5f; break;
        case 5: candidate.view_src=&t; break;
        case 6: candidate.ne[2]=2; break;
        }
        assert(!__wrap_lie_qual_reference_trace_callback(&candidate,false,&trace));
        assert(trace.failed && !writes);
    }
    for (size_t i=0; i<2; ++i) {
        t.op=i==0 ? GGML_OP_DSV4_HC_POST : GGML_OP_ADD;
        actual[last]=1;
        transfer.applied=transfer.failed=trace.failed=false;
        assert(__wrap_lie_qual_reference_trace_callback(&t,false,&trace));
        assert(recorded[last]==1 && actual[last]==3 && writes==i+1);
        assert(!__wrap_lie_qual_reference_trace_callback(&t,false,&trace) && writes==i+1);
    }
    char path[]="/tmp/lie-residual-row-XXXXXX";
    int fd=mkstemp(path);
    assert(fd>=0 && write(fd,actual,WIDTH*sizeof(float))==(ssize_t)(WIDTH*sizeof(float)));
    assert(!read_row(path,recorded));
    assert(pwrite(fd,actual,sizeof(actual),0)==(ssize_t)sizeof(actual));
    assert(read_row(path,recorded) && recorded[last]==actual[last]);
    assert(!close(fd) && !unlink(path));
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
    test_residual();
    return 0;
}
