/* SPDX-License-Identifier: MIT */
/* R49 link-only timing method, extended to direct demand and actual HIP upload.
 * Production core objects, numerical functions and I/O policy are unchanged. */
#define _GNU_SOURCE 1
#include "lie/row_stage.h"
#include <hip/hip_runtime_api.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#ifdef LIE_ROW_SERVICE_PROBE
bool lie_row_service_begin(void);
void lie_row_service_abort(void);
void lie_row_service_end(lie_row_ticket,const lie_row_completion *);
#endif
#ifdef LIE_ROW_SUBMISSION_PROBE
void lie_row_submission_residency(lie_row_reader *, const uint32_t *, size_t, uint64_t);
#endif
static _Thread_local struct {
    unsigned depth;
    uint64_t ordinal,copies,bytes,copy_ns;
    size_t expected_upload;
    lie_row_ticket upload_ticket;
    int valid;
} probe;
static uint64_t now_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)||t.tv_sec<0||t.tv_nsec<0||
       t.tv_nsec>=1000000000||(uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/1000000000)return 0;
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static void expected(const lie_row_completion *c,lie_row_ticket t) {
    /* completion.elements is the whole output, not the row width. */
    if(c&&c->status==LIE_ROW_OK&&c->rows>=512&&c->elements&&
       c->elements<=SIZE_MAX/sizeof(float)) {
        probe.expected_upload=c->elements*sizeof(float);
        probe.upload_ticket=t;
    }
}
static void emit(const char *event,lie_row_ticket t,lie_row_status status,
    const lie_row_completion *c,uint64_t a,uint64_t b,bool nested,
    const lie_row_reader_info *info,int info_status) {
    const bool copied=event[0]=='s'&&event[1]=='t';
    fprintf(stderr,"{\"ple_dependency_probe\":true,\"event\":\"%s\",\"ordinal\":%" PRIu64 ",\"thread_id\":%ld,\"instance\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"slot\":%u,\"status\":%d,\"io_status\":%d,\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64 ",\"clock_valid\":%s,\"nested_stage\":%s,\"rows\":%zu,\"elements\":%zu,\"submitted_ns\":%" PRIu64 ",\"ready_ns\":%" PRIu64 ",\"memcpy_calls\":%" PRIu64 ",\"memcpy_bytes\":%" PRIu64 ",\"memcpy_ns\":%" PRIu64 ",\"info_status\":%d,\"direct\":%s,\"readers\":%u,\"read_calls\":%" PRIu64 ",\"read_bytes\":%" PRIu64 ",\"unique_rows\":%" PRIu64 ",\"cache_hits\":%" PRIu64 "}\n",
        event,++probe.ordinal,(long)syscall(SYS_gettid),t.instance,t.generation,t.slot,
        (int)status,c?(int)c->status:-1,a,b,a&&b>=a&&(!copied||(probe.valid&&probe.copy_ns<=b-a))?"true":"false",nested?"true":"false",
        c?c->rows:0,c?c->elements:0,c?c->submitted_ns:0,c?c->ready_ns:0,
        copied?probe.copies:0,copied?probe.bytes:0,copied?probe.copy_ns:0,info_status,info&&info->direct?"true":"false",
        info?info->readers:0,info?info->read_calls:0,info?info->read_bytes:0,
        info?info->unique_rows:0,info?info->cache_hits:0);
}
void *__real_memcpy(void *,const void *,size_t);
void *__wrap_memcpy(void *dst,const void *src,size_t n) {
    if(!probe.depth||n<4096)return __real_memcpy(dst,src,n);
    int entry=errno;uint64_t a=now_ns();errno=entry;
    void *out=__real_memcpy(dst,src,n);int saved=errno;uint64_t b=now_ns();
    if(!a||b<a||probe.copies==UINT64_MAX||n>UINT64_MAX-probe.bytes||b-a>UINT64_MAX-probe.copy_ns)probe.valid=0;
    else{++probe.copies;probe.bytes+=n;probe.copy_ns+=b-a;}
    errno=saved;return out;
}
lie_row_status __real_lie_row_reader_submit(lie_row_reader *,const uint32_t *,size_t,
    float *,size_t,lie_row_priority,uint64_t,lie_row_ticket *);
lie_row_status __wrap_lie_row_reader_submit(lie_row_reader *r,const uint32_t *ids,size_t n,
    float *out,size_t cap,lie_row_priority priority,uint64_t tag,lie_row_ticket *ticket) {
    int entry=errno;
    if(n>=512)probe.expected_upload=0;
#ifdef LIE_ROW_SUBMISSION_PROBE
    if(n>=512)lie_row_submission_residency(r,ids,n,tag);
#endif
#ifdef LIE_ROW_SERVICE_PROBE
    if(n>=512)(void)lie_row_service_begin();
#endif
    uint64_t a=now_ns();errno=entry;
    lie_row_status rc=__real_lie_row_reader_submit(r,ids,n,out,cap,priority,tag,ticket);int saved=errno;uint64_t b=now_ns();
#ifdef LIE_ROW_SERVICE_PROBE
    if(n>=512&&rc!=LIE_ROW_OK)lie_row_service_abort();
#endif
    if(n>=512) {
        lie_row_reader_info info={0};int ir=(int)lie_row_reader_describe(r,&info);
        lie_row_completion c={.tag=tag,.rows=n,.status=rc};
        emit(priority==LIE_ROW_PREFETCH?"submit_prefetch":"submit_demand",
            rc==LIE_ROW_OK&&ticket?*ticket:(lie_row_ticket){0},rc,&c,a,b,probe.depth!=0,&info,ir);
    }
    errno=saved;return rc;
}
lie_row_status __real_lie_row_reader_wait(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r,lie_row_ticket ticket,lie_row_completion *out) {
    int entry=errno;uint64_t a=now_ns();errno=entry;
    lie_row_status rc=__real_lie_row_reader_wait(r,ticket,out);int saved=errno;uint64_t b=now_ns();
    const lie_row_completion *c=rc==LIE_ROW_OK?out:NULL;
    if(c&&c->rows>=512) {
#ifdef LIE_ROW_SERVICE_PROBE
        lie_row_service_end(ticket,c);
#endif
        lie_row_reader_info info={0};int ir=(int)lie_row_reader_describe(r,&info);
        emit("reader_wait",ticket,rc,c,a,b,probe.depth!=0,&info,ir);
        if(!probe.depth)expected(c,ticket);
    }
    errno=saved;return rc;
}
#ifdef LIE_ROW_SERVICE_PROBE
lie_row_status __real_lie_row_reader_collect(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __wrap_lie_row_reader_collect(lie_row_reader *r,lie_row_ticket ticket,lie_row_completion *out) {
    lie_row_status rc=__real_lie_row_reader_collect(r,ticket,out);
    int saved=errno;
    if(rc==LIE_ROW_OK&&out&&out->rows>=512)lie_row_service_end(ticket,out);
    errno=saved;return rc;
}
#endif
lie_row_status __real_lie_row_stage_copy_finish(lie_row_stage *,lie_row_ticket,bool,lie_row_completion *);
lie_row_status __wrap_lie_row_stage_copy_finish(lie_row_stage *s,lie_row_ticket t,bool wait,lie_row_completion *out) {
    if(probe.depth)return __real_lie_row_stage_copy_finish(s,t,wait,out);
    int entry=errno;
    ++probe.depth;probe.copies=probe.bytes=probe.copy_ns=0;probe.valid=1;
    uint64_t a=now_ns();errno=entry;
    lie_row_status rc=__real_lie_row_stage_copy_finish(s,t,wait,out);int saved=errno;uint64_t b=now_ns();--probe.depth;
    const lie_row_completion *c=rc==LIE_ROW_OK?out:NULL;
    if(c&&c->rows>=512) {
        emit(wait?"stage_finish_wait":"stage_finish_collect",t,rc,c,a,b,false,NULL,-1);
        expected(c,t);
    }
    errno=saved;return rc;
}
hipError_t __real_hipMemcpyAsync(void *,const void *,size_t,hipMemcpyKind,hipStream_t);
hipError_t __wrap_hipMemcpyAsync(void *dst,const void *src,size_t n,hipMemcpyKind kind,hipStream_t stream) {
    int entry=errno;
    const bool track=probe.expected_upload&&n==probe.expected_upload&&kind==hipMemcpyHostToDevice;
    uint64_t a=track?now_ns():0;errno=entry;
    hipError_t rc=__real_hipMemcpyAsync(dst,src,n,kind,stream);int saved=errno;uint64_t b=track?now_ns():0;
    if(track) {
        fprintf(stderr,"{\"ple_dependency_probe\":true,\"event\":\"upload_api\",\"ordinal\":%" PRIu64 ",\"thread_id\":%ld,\"instance\":%" PRIu64 ",\"generation\":%" PRIu64 ",\"slot\":%u,\"status\":%d,\"bytes\":%zu,\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64 ",\"clock_valid\":%s}\n",
            ++probe.ordinal,(long)syscall(SYS_gettid),probe.upload_ticket.instance,probe.upload_ticket.generation,probe.upload_ticket.slot,(int)rc,n,a,b,a&&b>=a?"true":"false");
        probe.expected_upload=0;
    }
    errno=saved;return rc;
}
