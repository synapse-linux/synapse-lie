/* SPDX-License-Identifier: MIT */
/* Link-time diagnostic only. C17 timestamps/metadata; no model computation. */
#include "lie/row_reader.h"
#include "lie/row_stage.h"
#include <hip/hip_runtime_api.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>

lie_row_status __real_lie_row_reader_wait(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __real_lie_row_stage_copy_finish(lie_row_stage *,lie_row_ticket,bool,lie_row_completion *);
hipError_t __real_hipMemcpyAsync(void *,const void *,size_t,hipMemcpyKind,hipStream_t);

typedef struct { uint64_t id,bytes; } pending_upload;
typedef struct { uint64_t id,parent,begin,cpu_begin;int marker; } wait_mark;
typedef struct {
    wait_mark mark;lie_row_ticket ticket;lie_row_completion completion;
    uint64_t end,cpu_end;lie_row_status status;const char *kind;int pop;bool valid;
} wait_event;
static atomic_uint_fast64_t sequence=ATOMIC_VAR_INIT(0);
static _Thread_local uint64_t active_wait;
static _Thread_local pending_upload pending;
static _Thread_local wait_event deferred;
static _Thread_local bool deferred_valid;

static uint64_t stamp(clockid_t clock) {
    struct timespec t;
    if(clock_gettime(clock,&t)!=0||t.tv_sec<0||t.tv_nsec<0||t.tv_nsec>=1000000000)
        return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static wait_mark begin_wait(const char *kind) {
    wait_mark m={.id=atomic_fetch_add_explicit(&sequence,1,memory_order_relaxed)+1,
                 .parent=active_wait};
    char name[96];(void)snprintf(name,sizeof(name),"LIE_PLE_WAIT:%s:%"PRIu64,kind,m.id);
    m.marker=roctxRangePushA(name);m.cpu_begin=stamp(CLOCK_THREAD_CPUTIME_ID);
    m.begin=stamp(CLOCK_MONOTONIC);active_wait=m.id;return m;
}
static void emit_wait(const wait_event *event) {
    const wait_mark m=event->mark;const lie_row_ticket ticket=event->ticket;
    const lie_row_completion *out=&event->completion;const bool valid=event->valid;
    const uint64_t rows=valid?out->rows:0,elements=valid?out->elements:0;
    uint64_t overwritten=0;
    if(!m.parent&&valid&&out->status==LIE_ROW_OK&&elements<=SIZE_MAX/sizeof(float)) {
        overwritten=pending.id;pending=(pending_upload){m.id,elements*sizeof(float)};
    }
    fprintf(stderr,"LIE_PLE_WAIT {\"abi\":1,\"id\":%"PRIu64",\"parent\":%"PRIu64
        ",\"source\":\"%s\",\"ticket_instance\":%"PRIu64",\"ticket_generation\":%"PRIu64
        ",\"ticket_slot\":%u,\"rows\":%"PRIu64",\"elements\":%"PRIu64
        ",\"rc\":%d,\"completion_status\":%d,\"submitted_ns\":%"PRIu64
        ",\"ready_ns\":%"PRIu64",\"begin_ns\":%"PRIu64",\"end_ns\":%"PRIu64
        ",\"cpu_begin_ns\":%"PRIu64",\"cpu_end_ns\":%"PRIu64
        ",\"marker_push\":%d,\"marker_pop\":%d,\"overwritten_upload\":%"PRIu64"}\n",
        m.id,m.parent,event->kind,ticket.instance,ticket.generation,ticket.slot,rows,elements,
        (int)event->status,valid?(int)out->status:-1,valid?out->submitted_ns:0,valid?out->ready_ns:0,
        m.begin,event->end,m.cpu_begin,event->cpu_end,m.marker,event->pop,overwritten);
}
static void end_wait(wait_mark m,const char *kind,lie_row_ticket ticket,
                     lie_row_status status,const lie_row_completion *out) {
    wait_event event={.mark=m,.ticket=ticket,.status=status,.kind=kind,
        .end=stamp(CLOCK_MONOTONIC),.cpu_end=stamp(CLOCK_THREAD_CPUTIME_ID)};
    event.pop=roctxRangePop();active_wait=m.parent;
    /* Only successful collect initializes completion. Refused/stale/pending
     * outcomes can leave it inaccessible: never inspect it in those cases. */
    event.valid=status==LIE_ROW_OK&&out;
    if(event.valid&&out->rows<2048)return;
    if(event.valid)event.completion=*out;
    if(m.parent) {
        /* A prepared copy has at most one underlying reader wait. Defer its
         * metadata print so stdio cannot inflate the measured outer copy. */
        if(deferred_valid)fprintf(stderr,"LIE_PLE_TIMING_ERROR nested-wait-overflow\n");
        deferred=event;deferred_valid=true;return;
    }
    if(deferred_valid){emit_wait(&deferred);deferred_valid=false;}
    emit_wait(&event);
}
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *reader,lie_row_ticket ticket,
                                         lie_row_completion *out) {
    const wait_mark m=begin_wait("reader");
    const lie_row_status rc=__real_lie_row_reader_wait(reader,ticket,out);
    end_wait(m,"reader",ticket,rc,out);return rc;
}
lie_row_status __wrap_lie_row_stage_copy_finish(lie_row_stage *stage,lie_row_ticket ticket,
                                               bool wait,lie_row_completion *out) {
    if(!wait)return __real_lie_row_stage_copy_finish(stage,ticket,wait,out);
    const wait_mark m=begin_wait("stage");
    const lie_row_status rc=__real_lie_row_stage_copy_finish(stage,ticket,wait,out);
    end_wait(m,"stage",ticket,rc,out);return rc;
}
hipError_t __wrap_hipMemcpyAsync(void *dst,const void *src,size_t bytes,
                                hipMemcpyKind kind,hipStream_t stream) {
    if(!pending.id||kind!=hipMemcpyHostToDevice||bytes!=pending.bytes)
        return __real_hipMemcpyAsync(dst,src,bytes,kind,stream);
    const pending_upload match=pending;pending=(pending_upload){0};
    char name[96];(void)snprintf(name,sizeof(name),"LIE_PLE_UPLOAD:%"PRIu64,match.id);
    const int push=roctxRangePushA(name);const uint64_t cpu_begin=stamp(CLOCK_THREAD_CPUTIME_ID),begin=stamp(CLOCK_MONOTONIC);
    const hipError_t rc=__real_hipMemcpyAsync(dst,src,bytes,kind,stream);
    const uint64_t end=stamp(CLOCK_MONOTONIC),cpu_end=stamp(CLOCK_THREAD_CPUTIME_ID);const int pop=roctxRangePop();
    fprintf(stderr,"LIE_PLE_UPLOAD {\"abi\":1,\"read_id\":%"PRIu64",\"bytes\":%zu,\"rc\":%d,"
        "\"dst\":%"PRIuPTR",\"src\":%"PRIuPTR",\"stream\":%"PRIuPTR
        ",\"begin_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"cpu_begin_ns\":%"PRIu64
        ",\"cpu_end_ns\":%"PRIu64",\"marker_push\":%d,\"marker_pop\":%d}\n",
        match.id,bytes,(int)rc,(uintptr_t)dst,(uintptr_t)src,(uintptr_t)stream,begin,end,cpu_begin,cpu_end,push,pop);
    return rc;
}
