/* SPDX-License-Identifier: MIT */
#include "reference-sqlite-qsa-budget.c"
#undef NDEBUG
#include <assert.h>
static char device;
static unsigned reads, writes, delegated;
static bool lost_write;
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) {return b!=(void *)&device;}
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) {
    assert(b==(void *)&device);return GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *x, size_t off, size_t n) {
    assert(!off && n==(size_t)(t->ne[0]*t->ne[1])*t->nb[0]); ++reads; memcpy(x,t->data,n);
}
void ggml_backend_tensor_set(struct ggml_tensor *t, const void *x, size_t off, size_t n) {
    assert(n==t->nb[0] && off/n<N); ++writes;
    if (!lost_write) memcpy((char *)t->data+off,x,n);
}
int __real_main(int argc,char **argv) {(void)argv; return argc==4 ? 0 : 7;}
bool lie_qual_row_transfer_load(const char *a,const char *b,const char *c) {(void)a;(void)b;(void)c;return true;}
int lie_qual_row_transfer_result(int status) {return status;}
bool lie_qual_row_transfer_observe(struct ggml_tensor *t,bool ask,void *data) {
    (void)t;(void)data;++delegated;return !ask;
}
enum trial { CONTROL, REDUCE, BAD_SCORE_GROUP, NONFINITE, BAD_PADDING, MISSING_WINNER,
             EXTRA_PAD, WRONG_BITS, DROP_WRITE, DUPLICATE };
static void exercise(enum trial mode, bool half) {
    enum { COLS=N+8 };
    float sc[COLS]; unsigned char mask[4*COLS];
    size_t word=half?2:4; uint32_t inf=half?0xfc00u:0xff800000u;
    memset(&probe,0,sizeof(probe)); probe.remove_extra=mode!=CONTROL;
    reads=writes=delegated=0; lost_write=mode==DROP_WRITE;
    for (unsigned i=0;i<COLS;++i) {
        sc[i]=i<N ? (float)(N-i/4) : -INFINITY;
        uint32_t bits=i<REF_KEYS ? 0 : inf;
        if (mode==MISSING_WINNER && i==8) bits=inf;
        if (mode==EXTRA_PAD && i==N) bits=0;
        if (mode==WRONG_BITS && i==REF_KEYS) bits=1;
        memcpy(mask+word*i,&bits,word);
    }
    if (mode==BAD_SCORE_GROUP) sc[0]+=0.5f;
    if (mode==NONFINITE) sc[8]=NAN;
    if (mode==BAD_PADDING) sc[N]=1;
    lie_qual_activation_trace sink={.geometry.position=N-1};
    lie_qual_reference_trace trace={.sink=&sink,.batch_rows=1};
    struct ggml_tensor t={.op=GGML_OP_ADD,.type=GGML_TYPE_F32,.name="indexer_score_tokens-47",
        .data=sc,.buffer=(void *)&device,.ne={COLS,1,1,1},.nb={4,4*COLS}};
    assert(!__wrap_lie_qual_reference_trace_callback(&t,true,&trace) && delegated==1);
    trace.active=true;
    assert(__wrap_lie_qual_reference_trace_callback(&t,true,&trace) && !reads);
    bool valid=mode!=BAD_SCORE_GROUP && mode!=NONFINITE && mode!=BAD_PADDING;
    assert(__wrap_lie_qual_reference_trace_callback(&t,false,&trace)==valid);
    if (!valid) {assert(trace.failed && !writes);return;}
    struct ggml_tensor fill={.op=GGML_OP_FILL,.ne={1,REF_KEYS,1,1}},ids={.type=GGML_TYPE_I32,.ne={REF_KEYS,1,1,1}};
    struct ggml_tensor root={.buffer=(void *)&device,.data=mask};
    struct ggml_tensor dst={.op=GGML_OP_SET_ROWS,.type=half?GGML_TYPE_F16:GGML_TYPE_F32,
        .ne={1,COLS,1,1},.nb={word,word},.data=mask,.view_src=&root,.src={&fill,&ids,&root}};
    assert(__wrap_lie_qual_reference_trace_callback(&dst,true,&trace));
    valid=mode==CONTROL || mode==REDUCE || mode==DUPLICATE;
    assert(__wrap_lie_qual_reference_trace_callback(&dst,false,&trace)==valid);
    assert(probe.applied==valid && probe.failed==!valid);
    if (valid) {
        assert(writes==3 && probe.extra[0]==BUDGET && probe.extra[2]==BUDGET+2);
        for (unsigned i=0;i<COLS;++i) {
            uint32_t bits=0; memcpy(&bits,mask+word*i,word);
            assert(bits==(i<(mode==CONTROL?REF_KEYS:BUDGET)?0:inf));
        }
        if (mode==DUPLICATE) assert(!__wrap_lie_qual_reference_trace_callback(&dst,false,&trace) && writes==3);
    } else assert(writes==(mode==DROP_WRITE ? 3u : 0u));
}
int main(void) {
    for (enum trial i=CONTROL;i<=DUPLICATE;++i) {
        exercise(i,false);exercise(i,true);
    }
    return 0;
}
