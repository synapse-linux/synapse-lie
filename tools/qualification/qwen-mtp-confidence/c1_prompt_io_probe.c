/* SPDX-License-Identifier: MIT */
/* C1 diagnostic for a single prepared 2048-token prompt per job.
 * No clock or I/O samples in subsequent decode batches. */
#define _POSIX_C_SOURCE 200809L
#include "core_decode_internal.h"
#include "lie/qwen_preparation.h"
#include "lie/row_reader.h"
#include "artifact_sha256.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint64_t ns, bytes, overhead;
} mark;
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}
static mark sample(void) {
    int saved = errno;
    mark m = {.ns=now()};
    FILE *f = fopen("/proc/self/io","r");
    char line[128];
    if (!f) abort();
    while (fgets(line,sizeof(line),f) &&
           sscanf(line,"read_bytes: %" SCNu64, &m.bytes)!=1) {}
    if (feof(f) || ferror(f) || fclose(f)) abort();
    m.overhead = now()-m.ns;
    errno = saved;
    return m;
}
typedef struct {
    mark prep, submit, sent, begin, joined, end, publish;
    uint64_t need, hash_time;
    lie_row_reader_info before, after;
    lie_row_completion completion;
    lie_row_ticket ticket;
    size_t pending;
    int wait;
    bool active;
    char ids[65];
} observation;
static _Thread_local observation p;

extern lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *,
    size_t, const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *a,
    const lie_qwen_preparation_sequence *s, uint32_t b, const int32_t *h,
    size_t nh, const int32_t *t, size_t nt, uint64_t *ticket, lie_error *e) {
    if (getenv("G01_READ_CLOCK") && !b && nt==2048) {
        if (p.active) abort();
        p=(observation){.active=true,.prep=sample()};
    }
    return __real_lie_qwen_preparation_submit(a,s,b,h,nh,t,nt,ticket,e);
}
extern lie_row_status __real_lie_row_reader_submit(lie_row_reader *, const uint32_t *,
    size_t, float *, size_t, lie_row_priority, uint64_t, lie_row_ticket *);
lie_row_status __wrap_lie_row_reader_submit(lie_row_reader *r, const uint32_t *ids,
    size_t n, float *o, size_t cap, lie_row_priority pr, uint64_t tag, lie_row_ticket *t) {
    bool capture=p.active && !p.end.ns && n==32768;
    if (capture) {
        if (p.submit.ns || lie_row_reader_describe(r,&p.before)!=LIE_ROW_OK) abort();
        uint64_t start=now();
        lie_artifact_sha256 h;
        lie_artifact_sha256_init(&h);
        lie_artifact_sha256_update(&h,ids,n*sizeof(*ids));
        lie_artifact_sha256_finish(&h,p.ids);
        p.hash_time=now()-start;
        p.submit=sample();
    }
    lie_row_status rc=__real_lie_row_reader_submit(r,ids,n,o,cap,pr,tag,t);
    if (capture && rc==LIE_ROW_OK) {
        p.sent=sample();
        p.ticket=*t;
    }
    return rc;
}
typedef lie_row_status join_fn(lie_row_reader *,lie_row_ticket,lie_row_completion *);
extern join_fn __real_lie_row_reader_wait, __real_lie_row_reader_collect;
static lie_row_status observe_join(join_fn *fn, int wait, lie_row_reader *r,
                                   lie_row_ticket t, lie_row_completion *c) {
    bool capture=p.active && p.sent.ns && !p.joined.ns &&
        t.instance==p.ticket.instance && t.generation==p.ticket.generation && t.slot==p.ticket.slot;
    uint64_t start=capture ? now() : 0;
    lie_row_status rc=fn(r,t,c);
    if (capture && rc==LIE_ROW_PENDING) ++p.pending;
    if (capture && rc==LIE_ROW_OK) {
        p.joined=sample();
        p.need=start;
        p.wait=wait;
        p.completion=*c;
        if (lie_row_reader_describe(r,&p.after)!=LIE_ROW_OK) abort();
    }
    return rc;
}
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r, lie_row_ticket t,lie_row_completion *c) {
    return observe_join(__real_lie_row_reader_wait,1,r,t,c);
}
lie_row_status __wrap_lie_row_reader_collect(lie_row_reader *r, lie_row_ticket t,lie_row_completion *c) {
    return observe_join(__real_lie_row_reader_collect,0,r,t,c);
}
extern lie_status __real_lie_sequence_prefill(lie_sequence *,const int32_t *,size_t,lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s,const int32_t *ids,size_t n,lie_error *e) {
    if (p.active) p.begin=sample();
    lie_status rc=__real_lie_sequence_prefill(s,ids,n,e);
    if (p.active) p.end=sample();
    return rc;
}
static void emit(void) {
    int saved=errno;
    uint64_t overhead=p.hash_time;
    fprintf(stderr,"G01_PLE {\"ids\":\"%s\"",p.ids);
#define VALUE(k,v) fprintf(stderr,",\"" #k "\":%" PRIu64,(uint64_t)(v))
#define MARK(k) do { VALUE(k,p.k.ns); VALUE(k##_bytes,p.k.bytes); overhead+=p.k.overhead; } while (0)
#define DELTA(k) VALUE(k,p.after.k-p.before.k)
    MARK(prep); MARK(submit); MARK(sent); MARK(begin); MARK(joined); MARK(end); MARK(publish);
    VALUE(overhead,overhead); VALUE(need,p.need); VALUE(wait,p.wait); VALUE(pending,p.pending);
    VALUE(submitted,p.completion.submitted_ns); VALUE(ready,p.completion.ready_ns);
    VALUE(rows,p.completion.rows); VALUE(status,p.completion.status);
    VALUE(readers,p.after.readers); VALUE(direct,p.after.direct); VALUE(row_bytes,p.after.row_bytes);
    DELTA(unique_rows); DELTA(cache_hits); DELTA(read_calls); DELTA(read_bytes); DELTA(io_failures);
    fprintf(stderr,"}\n");
    errno=saved;
}
#define ARGS lie_core *w,lie_inference_row *rows,const size_t *indices,size_t n, \
    const bool *forced,const lie_core_decode_output *out,lie_status rc,lie_error *e,bool selected
extern bool __real_lie_core_publish_decode_batch(ARGS);
bool __wrap_lie_core_publish_decode_batch(ARGS) {
    if (p.active) {
        p.publish=sample();
        p.active=false;
        emit();
    }
    return __real_lie_core_publish_decode_batch(w,rows,indices,n,forced,out,rc,e,selected);
}
