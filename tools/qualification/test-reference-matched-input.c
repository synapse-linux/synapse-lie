/* SPDX-License-Identifier: MIT */
/* CPU-only device mock. Exercise both cache transfers and the following residual
 * transfer on independently supplied bytes, including their ordering and status. */
#include "reference_activation_trace.h"
#include "reference_gdn_boundary.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int __wrap_main(int, char **);
bool __wrap_lie_qual_reference_trace_batch(lie_qual_reference_trace *, uint64_t, uint64_t);
bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *, bool, void *);

enum { WIDTH = 2560, STREAMS = 4 };
static char **files;
static unsigned writes, observations;
static char device;

static void read_floats(const char *path, float *dest, size_t count) {
    FILE *f = fopen(path, "rb");
    assert(f && fread(dest, sizeof(float), count, f) == count);
    assert(fgetc(f) == EOF && !ferror(f) && !fclose(f));
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) { return buffer != (void *)&device; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    assert(buffer == (void *)&device);
    return GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t off, size_t bytes) {
    assert(!off && bytes == (size_t)(t->ne[0]*t->ne[1])*sizeof(float));
    memcpy(out, t->data, bytes);
}
void ggml_backend_tensor_set(struct ggml_tensor *t, const void *src, size_t off, size_t bytes) {
    assert(!off && bytes == (size_t)(t->ne[0]*t->ne[1])*sizeof(float));
    ++writes;
    memcpy(t->data, src, bytes);
}
bool __real_lie_qual_reference_trace_batch(lie_qual_reference_trace *trace, uint64_t start, uint64_t count) {
    trace->active = count == 1 && start == trace->sink->geometry.position;
    trace->batch_rows = count;
    return true;
}
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *t, bool ask, void *opaque) {
    lie_qual_reference_trace *trace = opaque;
    assert(trace->active && !strcmp(t->name,"l_last-45"));
    if (!ask) {
        ++observations;
        ggml_backend_tensor_get(t, trace->row, 0, trace->row_bytes);
    }
    return true;
}

static void apply_cache(lie_qual_reference_trace *trace, bool state) {
    size_t n = state ? GDN46_STATE_VALUES : GDN46_CONV_VALUES;
    float *actual = malloc(n*sizeof(float)), *donor = malloc(n*sizeof(float));
    assert(actual && donor);
    read_floats(files[state ? 5 : 6], actual, n);
    read_floats(files[state ? 7 : 8], donor, n);
    struct ggml_tensor root = {.type=GGML_TYPE_F32, .ne={(int64_t)n,1,1,1},
        .nb={sizeof(float),n*sizeof(float)}, .data=actual, .buffer=(void *)&device};
    strcpy(root.name,state ? "cache_s_l46" : "cache_r_l46");
    struct ggml_tensor dst=root, copy=root;
    dst.op=GGML_OP_VIEW;
    dst.view_src=copy.view_src=&root;
    struct ggml_tensor src={.type=GGML_TYPE_F32, .op=state ? GGML_OP_VIEW : GGML_OP_CONT,
        .ne={state ? 128 : 3,state ? 128 : 10240,state ? 48 : 1,1}};
    if (state) strcpy(src.name,"new_state-46");
    copy.op=GGML_OP_CPY;
    copy.src[0]=&src;
    copy.src[1]=&dst;
    assert(__wrap_lie_qual_reference_trace_callback(&copy,true,trace));
    assert(__wrap_lie_qual_reference_trace_callback(&copy,false,trace));
    assert(!memcmp(actual,donor,n*sizeof(float)));
    free(actual);
    free(donor);
}

int __real_main(int argc, char **argv) {
    assert(argc==5 && !strcmp(argv[4],"out"));
    const char *scenario=argv[1];
    float actual[WIDTH*STREAMS], expected[WIDTH*STREAMS], donor[WIDTH*STREAMS], recorded[WIDTH*STREAMS];
    lie_qual_activation_trace sink={.geometry.position=5367};
    lie_qual_reference_trace trace={.sink=&sink, .row=recorded, .row_bytes=sizeof(recorded)};
    assert(__wrap_lie_qual_reference_trace_batch(&trace,5366,1));
    apply_cache(&trace,true);
    if (!strcmp(scenario,"missing-history")) {
        assert(!__wrap_lie_qual_reference_trace_batch(&trace,5367,1));
        return 0;
    }
    apply_cache(&trace,false);
    assert(writes==2 && __wrap_lie_qual_reference_trace_batch(&trace,5367,1));
    if (!strcmp(scenario,"missing-row")) return 0;
    read_floats(files[9],expected,WIDTH*STREAMS);
    read_floats(files[10],donor,WIDTH*STREAMS);
    memcpy(actual,expected,sizeof(actual));
    struct ggml_tensor t={.type=GGML_TYPE_F32,.op=GGML_OP_ADD,.name="l_last-45",
        .ne={WIDTH,STREAMS,1,1},.nb={sizeof(float),WIDTH*sizeof(float)},.data=actual,.buffer=(void *)&device};
    assert(__wrap_lie_qual_reference_trace_callback(&t,true,&trace) && observations==0 && writes==2);
    if (!strcmp(scenario,"wrong-row")) {
        actual[0] = actual[0] == 0.0f ? 1.0f : -actual[0];
        assert(!__wrap_lie_qual_reference_trace_callback(&t,false,&trace) && writes==2 && trace.failed);
        return 0;
    }
    assert(__wrap_lie_qual_reference_trace_callback(&t,false,&trace));
    assert(observations==1 && writes==3 && !memcmp(recorded,expected,sizeof(expected)));
    assert(!memcmp(actual,donor,sizeof(donor)));
    return !strcmp(scenario,"inner-error") ? 7 : 0;
}
int main(int argc, char **argv) {
    assert(argc==11);
    files=argv;
    int expected=!strcmp(argv[1],"positive") ? 0 : !strcmp(argv[1],"inner-error") ? 7 : 1;
    int actual=__wrap_main(argc,argv);
    assert(actual==expected);
    return 0;
}
