/* SPDX-License-Identifier: MIT */
/* Deferred-copy runtime fixture, no GPU or CPU numerical inference. */
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_affine4.h"
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_draft_weights.h"
#include "lie/qwen_ple_pipeline.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
enum { ALLOC,COPY,DRAIN,FREE,DESTROY,EXPAND,CREATE,HOST_ALLOC,HOST_FREE,EVENT_CREATE,EVENT_RECORD,EVENT_WAIT,EVENT_FREE,NCALLS };
static unsigned calls[NCALLS],failure[NCALLS],allocations,streams;static int device;
static atomic_size_t reads;static size_t fail_read;
typedef struct {int fd;off_t at;size_t bytes;} source_read;
static source_read source_trace[4096];static unsigned source_count,trace_source;
struct test_cuda_stream { struct { void *dst;const void *src;size_t bytes; } jobs[8];unsigned count;uint64_t issued,completed; };
struct test_cuda_event {cudaStream_t stream;uint64_t target;};
static enum cudaStreamCaptureMode capture_mode=cudaStreamCaptureModeGlobal;
static unsigned host_allocations,events;
static unsigned max_pending,next_copy_after_expand;
static cudaStream_t active;
static int rejected(unsigned kind) { return ++calls[kind]==failure[kind]; }
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) {
    if(trace_source) {assert(source_count<4096);source_trace[source_count++]=(source_read){fd,at,n};}
    if(++reads==fail_read) { errno=EIO;return -1; }return __real_pread(fd,p,n,at);
}
cudaError_t cudaGetDevice(int *p) { *p=device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected failure"; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    if(!mode)return cudaErrorUnknown;
    enum cudaStreamCaptureMode previous=capture_mode;capture_mode=*mode;*mode=previous;return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *p,unsigned flags) {
    assert(flags==cudaStreamNonBlocking && !active);if(rejected(CREATE))return cudaErrorUnknown;
    *p=calloc(1,sizeof(**p));assert(*p);active=*p;++streams;return cudaSuccess;
}
static void complete_to(cudaStream_t s,uint64_t target) {
    assert(s==active && target<=s->issued);
    while(s->completed<target) {
        assert(s->count);if(s->jobs[0].src)memcpy(s->jobs[0].dst,s->jobs[0].src,s->jobs[0].bytes);else memset(s->jobs[0].dst,0,s->jobs[0].bytes);
        --s->count;++s->completed;memmove(s->jobs,s->jobs+1,s->count*sizeof(s->jobs[0]));
    }
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {assert(s==active);if(rejected(DRAIN))return cudaErrorUnknown;complete_to(s,s->issued);return cudaSuccess;}
cudaError_t cudaStreamDestroy(cudaStream_t s) { assert(s==active && !s->count);if(rejected(DESTROY))return cudaErrorUnknown;free(s);active=NULL;--streams;return cudaSuccess; }
cudaError_t cudaMalloc(void **p,size_t n) { if(rejected(ALLOC))return cudaErrorUnknown;*p=malloc(n);assert(*p);++allocations;return cudaSuccess; }
cudaError_t cudaFree(void *p) { assert(p && active && !active->count);if(rejected(FREE))return cudaErrorUnknown;free(p);--allocations;return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,cudaStream_t stream) {
    assert(stream==active && stream->count<8 && kind==cudaMemcpyHostToDevice);if(rejected(COPY))return cudaErrorUnknown;
    unsigned at=stream->count++;stream->jobs[at].dst=d;stream->jobs[at].src=s;stream->jobs[at].bytes=n;
    if(stream->count>max_pending)max_pending=stream->count;
    ++stream->issued;
    return cudaSuccess;
}
cudaError_t cudaMallocHost(void **p,size_t n) {if(rejected(HOST_ALLOC))return cudaErrorUnknown;*p=malloc(n);assert(*p);++host_allocations;return cudaSuccess;}
cudaError_t cudaFreeHost(void *p) {assert(p && active && !active->count);if(rejected(HOST_FREE))return cudaErrorUnknown;free(p);--host_allocations;return cudaSuccess;}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {assert(flags==cudaEventDisableTiming);if(rejected(EVENT_CREATE))return cudaErrorUnknown;*out=calloc(1,sizeof(**out));assert(*out);++events;return cudaSuccess;}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {assert(stream==active);if(rejected(EVENT_RECORD))return cudaErrorUnknown;event->stream=stream;event->target=stream->issued;return cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t event) {assert(event && event->stream==active);return event->stream->completed>=event->target?cudaSuccess:cudaErrorNotReady;}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {assert(event && event->stream==active);if(rejected(EVENT_WAIT))return cudaErrorUnknown;complete_to(event->stream,event->target);return cudaSuccess;}
cudaError_t cudaEventDestroy(cudaEvent_t event) {assert(event);if(rejected(EVENT_FREE))return cudaErrorUnknown;free(event);--events;return cudaSuccess;}
lie_status lie_cuda_affine4_expand_enqueue(const lie_cuda_affine4_expand_args *a,lie_error *e) {
    (void)e;assert(a->stream==active && active->count<2);if(rejected(EXPAND))return LIE_BACKEND_FAILED;
    unsigned at=active->count++;active->jobs[at].dst=a->output.data;active->jobs[at].bytes=a->output.bytes;active->jobs[at].src=NULL;
    ++active->issued;next_copy_after_expand=calls[COPY]+1;if(active->count>max_pending)max_pending=active->count;return LIE_OK;
}
static void reset(void) { assert(!allocations && !streams && !active && !host_allocations && !events);memset(calls,0,sizeof(calls));memset(failure,0,sizeof(failure));fail_read=0;device=0;max_pending=0;next_copy_after_expand=0; }
static lie_error error;
static const lie_cuda_qwen_weight_options budgets={128u*1024u*1024u,32u*1024u*1024u};
static lie_cuda_qwen_weights *create(lie_qwen_model_weights *host) {
    lie_cuda_qwen_weights *w=NULL;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_OK);return w;
}
typedef struct {unsigned char *data;size_t bytes;} saved_span;
typedef struct {saved_span spans[256];uint32_t count,at,compare;} saved_weights;
static void saved_add(saved_weights *saved,lie_cuda_span span) {
    if (!span.bytes) return;
    assert(span.data && saved->at < 256);
    saved_span *s=saved->spans+saved->at++;
    if(saved->compare)assert(s->bytes==span.bytes && !memcmp(s->data,span.data,span.bytes));
    else {s->data=malloc(span.bytes);assert(s->data);s->bytes=span.bytes;memcpy(s->data,span.data,span.bytes);}
}
static void saved_matrix(saved_weights *saved,const lie_cuda_qwen_matrix *m) {
    saved_add(saved,m->words);saved_add(saved,m->scales);saved_add(saved,m->biases);
}
static void saved_hc(saved_weights *saved,const lie_cuda_qwen_hc_weights *hc) {
    saved_matrix(saved,&hc->down);saved_matrix(saved,&hc->up);
    saved_matrix(saved,&hc->down_tiled);saved_matrix(saved,&hc->up_tiled);saved_add(saved,hc->scale);
}
static void saved_layer(saved_weights *saved,const lie_cuda_qwen_layer_weights *l) {
    saved_hc(saved,&l->hc[0]);saved_hc(saved,&l->hc[1]);saved_matrix(saved,&l->branch.input);saved_matrix(saved,&l->branch.output);
    saved_add(saved,l->branch.parameters);saved_add(saved,l->router);saved_add(saved,l->gate_up);saved_add(saved,l->down);
}
static void saved_collect(saved_weights *saved,lie_cuda_qwen_weights *w,const lie_qwen_mlx_config *c) {
    saved->at=0;assert(lie_cuda_qwen_weights_pin(w,&error)==LIE_OK);
    const lie_cuda_qwen_global_weights *g=lie_cuda_qwen_weights_global(w);assert(g);
    saved_matrix(saved,&g->embedding);saved_matrix(saved,&g->head);saved_hc(saved,&g->mixer);
    for(uint32_t i=0;i<c->layers;++i)saved_layer(saved,lie_cuda_qwen_weights_layer(w,i));
    for(uint32_t i=0;i<c->ple_count;++i) {const lie_cuda_qwen_ple_weights *p=lie_cuda_qwen_weights_ple(w,i);assert(p && p->embedding_scale==1.f);
        saved_matrix(saved,&p->key);saved_matrix(saved,&p->value);saved_add(saved,p->parameters);}
    if(c->mtp_layers) {
        const lie_cuda_qwen_mtp_weights *m=lie_cuda_qwen_weights_mtp(w);assert(m);
        for(uint32_t i=0;i<2;++i) {saved_matrix(saved,&m->fc[i]);saved_add(saved,m->norms[i]);}
        saved_layer(saved,&m->layer);saved_hc(saved,&m->mixer);
        const lie_cuda_qwen_draft_weights *d=lie_cuda_qwen_weights_draft(w);assert(d);saved_matrix(saved,&d->head);saved_add(saved,d->ids);
    }
    if(saved->compare)assert(saved->at==saved->count);else saved->count=saved->at;
    assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK);
}
typedef struct {
    lie_cuda_qwen_weights *w;unsigned calls,cancel_at,fault_kind,fault_at;
    lie_cuda_qwen_weight_load_phase phases[16];uint32_t ordinals[16];
} load_boundaries;
static lie_status before_text(void *context,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    load_boundaries *b=context;assert(b->calls<16);b->phases[b->calls]=phase;b->ordinals[b->calls]=ordinal;++b->calls;
    lie_cuda_qwen_weight_state a,z;lie_error local={0};lie_cuda_qwen_weights *loan=b->w;
    assert(lie_cuda_qwen_weights_snapshot(b->w,&a,&local)==LIE_OK);
    assert(lie_cuda_qwen_weights_pin(b->w,&local)==LIE_INVALID && lie_cuda_qwen_weights_load(b->w,0,&local)==LIE_INVALID);
    assert(lie_cuda_qwen_weights_load_text(b->w,NULL,&local)==LIE_INVALID);
    assert(lie_cuda_qwen_weights_close(&loan,&local)==LIE_INVALID && loan==b->w);
    assert(lie_cuda_qwen_weights_snapshot(b->w,&z,&local)==LIE_OK && !memcmp(&a,&z,sizeof(a)));
    if(b->calls==b->fault_at) {assert(b->fault_kind<NCALLS);failure[b->fault_kind]=calls[b->fault_kind]+1;}
    if(b->calls==b->cancel_at) {if(e)strcpy(e->message,"Synthetic cold-loading cancellation");return LIE_CANCELLED;}
    return LIE_OK;
}
static source_read named_read(lie_status status) {
    assert(status==LIE_OK && source_count);trace_source=0;return source_trace[0];
}
static unsigned read_position(source_read role) {
    for(unsigned i=0;i<source_count;++i)if(role.fd==source_trace[i].fd && role.at==source_trace[i].at && role.bytes==source_trace[i].bytes)return i;
    assert(!"Named weight read missing from actual cold loader");return 0;
}
static void original_text_loading(lie_qwen_model_weights *host) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);assert(c->layers==2 && c->ple_count==1);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(host,&info,&error)==LIE_OK);
    saved_weights saved={0};reset();lie_cuda_qwen_weights *w=create(host);
    for(uint32_t i=0;i<lie_qwen_model_weights_groups(host);++i)assert(lie_cuda_qwen_weights_load(w,i,&error)==LIE_OK);
    saved_collect(&saved,w,c);assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    /* Name actual file/range reads independently using the public bindings.
     * The later assertion observes real pread order, not callback labels. */
    void *raw=malloc((size_t)info.staging_bytes);assert(raw);source_read embedding,head,mixer,decoder[2],ple,mtp={0};
    const lie_qwen_io_weights *io=lie_qwen_model_weights_io(host);lie_qwen_io_weight_layout shape;
    assert(lie_qwen_io_weights_layout(io,&shape,&error)==LIE_OK);
    source_count=0;trace_source=1;embedding=named_read(lie_qwen_io_weights_read(io,0,0,c->vocab,raw,(size_t)info.staging_bytes,&error));
    source_count=0;trace_source=1;head=named_read(lie_qwen_io_weights_read(io,1,0,c->vocab,raw,(size_t)info.staging_bytes,&error));
    source_count=0;trace_source=1;mixer=named_read(lie_qwen_hc_weights_matrix(lie_qwen_model_weights_mixer(host),0,raw,(size_t)info.staging_bytes,&error));
    for(uint32_t i=0;i<2;++i) {source_count=0;trace_source=1;
        decoder[i]=named_read(lie_qwen_hc_weights_matrix(lie_qwen_model_weights_layer(host,i)->hc[0],0,raw,(size_t)info.staging_bytes,&error));}
    source_count=0;trace_source=1;ple=named_read(lie_qwen_ple_weights_matrix(lie_qwen_model_weights_ple(host,0),0,raw,(size_t)info.staging_bytes,&error));
    if(c->mtp_layers) {source_count=0;trace_source=1;mtp=named_read(lie_qwen_mtp_weights_matrix(lie_qwen_model_weights_mtp(host),0,raw,(size_t)info.staging_bytes,&error));}
    free(raw);source_count=0;trace_source=1;w=create(host);
    load_boundaries b={.w=w,.fault_kind=NCALLS};lie_cuda_qwen_weight_load_control control={1,sizeof(control),&b,before_text};
    assert(lie_cuda_qwen_weights_load_text(w,&control,&error)==LIE_OK);trace_source=0;
    unsigned embed_at=read_position(embedding),head_at=read_position(head),mix_at=read_position(mixer),ple_at=read_position(ple);
    unsigned dec_at[]={read_position(decoder[0]),read_position(decoder[1])};
    assert(embed_at==0 && dec_at[0]>embed_at && dec_at[1]>dec_at[0] && mix_at>dec_at[1] && head_at>mix_at);
    assert(ple_at>dec_at[c->ple_layers[0]] && ple_at<(c->ple_layers[0]==0?dec_at[1]:mix_at));
    if(c->mtp_layers)assert(read_position(mtp)>head_at);
    unsigned boundaries=b.calls;assert(boundaries==c->layers+c->ple_count+3+(c->mtp_layers!=0));
    saved.compare=1;saved_collect(&saved,w,c);lie_cuda_qwen_weight_state state;
    assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.ready && !state.failed && state.device_bytes==info.packed_bytes && state.source_bytes==info.payload_bytes);
    assert(lie_cuda_qwen_weights_load_text(w,&control,&error)==LIE_INVALID && b.calls==boundaries);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    for(unsigned at=1;at<=boundaries;++at) {
        w=create(host);b=(load_boundaries){.w=w,.cancel_at=at,.fault_kind=NCALLS};
        assert(lie_cuda_qwen_weights_load_text(w,&control,&error)==LIE_CANCELLED && b.calls==at);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.failed && !state.ready && !state.pins);
        assert(lie_cuda_qwen_weights_load_text(w,NULL,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    /* A transfer/drain failure at each actual loading stage retains every
     * unpublished arena/staging loan through a failing cleanup drain/retry. */
    const unsigned kinds[]={COPY,DRAIN};
    for(unsigned kind=0;kind<2;++kind)for(unsigned at=1;at<=boundaries;++at) {
        w=create(host);b=(load_boundaries){.w=w,.fault_kind=kinds[kind],.fault_at=at};
        assert(lie_cuda_qwen_weights_load_text(w,&control,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));failure[DRAIN]=calls[DRAIN]+1;
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    for(unsigned budget=0;budget<2;++budget) {
        lie_cuda_qwen_weight_options small=budgets;if(budget)small.staging_budget_bytes=info.staging_bytes-1;else small.device_budget_bytes=info.packed_bytes-1;
        assert(lie_cuda_qwen_weights_create(host,&small,&w,&error)==LIE_OK);size_t before=reads;b=(load_boundaries){.w=w,.fault_kind=NCALLS};
        assert(lie_cuda_qwen_weights_load_text(w,&control,&error)==LIE_RESOURCE_LIMIT && !b.calls && reads==before && !allocations);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && !state.failed && !state.device_bytes);
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    for(uint32_t i=0;i<saved.count;++i)free(saved.spans[i].data);
    printf("Original whole text loading: named source read order, %u exact resident spans, %u cancellation/transfer/drain controls and complete budget preflight PASS (HOST STUB ONLY)\n",saved.count,boundaries*3);
}
typedef struct {lie_qwen_ple_pipeline *pipeline;uint32_t fail_head,saw_ple,saw_head;} cold_control;
static lie_status cold_before(void *context,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    (void)e;cold_control *c=context;lie_qwen_ple_startup_state state;
    assert(lie_qwen_ple_pipeline_startup_snapshot(c->pipeline,&state,&error)==LIE_OK);
    if(phase==LIE_QW_LOAD_PLE) {assert(ordinal==0 && !state.started);++c->saw_ple;}
    if(phase==LIE_QW_LOAD_HEAD) {assert(state.started==1);++c->saw_head;if(c->fail_head)return LIE_CANCELLED;}
    return LIE_OK;
}
static void cold_notice(lie_wake *wake) {
    struct pollfd fd={lie_wake_fd(wake,LIE_WAKE_NOTICE),POLLIN,0};int r;do {r=poll(&fd,1,5000);} while(r<0 && errno==EINTR);assert(r==1);
}
static void cold_loading(lie_qwen_model_weights *host) {
    for(unsigned failure_case=0;failure_case<2;++failure_case) {
        reset();trace_source=0;lie_wake *wake=NULL;lie_wake_options wo={8,lie_wake_storage()};assert(lie_wake_create(&wo,&wake,&error)==LIE_OK);
        lie_io *direct=NULL;lie_io_options qo={2,128,SIZE_MAX,1};assert(lie_io_create_notified(&qo,wake,&direct)==LIE_IO_OK);
        lie_qwen_ple_pipeline *pipeline=NULL;lie_qwen_ple_pipeline_options po={8,4,4,UINT64_MAX};assert(lie_qwen_ple_pipeline_create(host,direct,wake,&po,&pipeline,&error)==LIE_OK);
        lie_qwen_ple_startup_sizes plan;assert(lie_qwen_ple_pipeline_startup_plan(host,&plan,&error)==LIE_OK);
        assert(lie_qwen_ple_pipeline_startup_enable(pipeline,plan.total_bytes,&error)==LIE_OK);
        lie_cuda_qwen_weights *w=create(host);cold_control c={.pipeline=pipeline,.fail_head=failure_case};
        lie_cuda_qwen_weight_load_control control={1,sizeof(control),&c,cold_before};
        assert(lie_cuda_qwen_weights_load_text_tables(w,pipeline,&control,&error)==(failure_case?LIE_CANCELLED:LIE_OK));
        assert(c.saw_ple==1 && c.saw_head==1);uint32_t ready=0;
        for(;;) {lie_wake_events events;assert(lie_wake_drain(wake,&events,&error)==LIE_OK);
            assert(lie_qwen_ple_pipeline_startup_poll(pipeline,&ready,&error)==LIE_OK);if(ready)break;cold_notice(wake);}
        lie_qwen_ple_startup_state state;assert(lie_qwen_ple_pipeline_startup_snapshot(pipeline,&state,&error)==LIE_OK);
        assert(state.sealed && state.loaded==!failure_case && state.started==1 && state.complete==1 && !state.pending && !state.live_scratch_bytes);
        assert(lie_qwen_ple_pipeline_startup_ready(pipeline,&error)==(failure_case?LIE_INVALID:LIE_OK));
        for(;;) {lie_wake_events events;assert(lie_wake_drain(wake,&events,&error)==LIE_OK);
            lie_status r=lie_qwen_ple_pipeline_close(&pipeline,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID);cold_notice(wake);}
        assert(lie_io_stop(direct)==LIE_IO_OK);
        for(;;) {lie_wake_events events;assert(lie_wake_drain(wake,&events,&error)==LIE_OK);
            lie_io_status r=lie_io_close(&direct);if(r==LIE_IO_OK)break;assert(r==LIE_IO_BUSY);cold_notice(wake);}
        assert(lie_wake_close(&wake,&error)==LIE_OK && lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    puts("Actual original-order weight body selects full-table startup at PLE and drains loading failure: PASS (HOST ONLY)");
}
static void direct_loading(lie_qwen_model_weights *host) {
    lie_cuda_qwen_weight_reader_sizes plan;assert(lie_cuda_qwen_weights_reader_plan(host,&plan,&error)==LIE_OK);
    assert(plan.reader.pinned_bytes==2ull*LIE_DIRECT_READ_SLOT_BYTES && plan.total_bytes==plan.reader.total_bytes+plan.fallback_bytes);
    reset();lie_cuda_qwen_weights *w=create(host);size_t before=reads;
    assert(lie_cuda_qwen_weights_load_text_direct(w,NULL,plan.total_bytes-1,&error)==LIE_RESOURCE_LIMIT);
    assert(reads==before && !allocations && !host_allocations && !events);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    saved_weights saved={0};w=create(host);assert(lie_cuda_qwen_weights_load_text(w,NULL,&error)==LIE_OK);
    saved_collect(&saved,w,lie_qwen_model_weights_config(host));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    w=create(host);assert(lie_cuda_qwen_weights_load_text_direct(w,NULL,plan.total_bytes,&error)==LIE_OK);
    /* Three raw planes alternate the original two slots; the third waits the
     * first copy, leaving the second in flight. No per-plane stream drain. */
    assert(calls[HOST_ALLOC]==2 && calls[HOST_FREE]==2 && calls[EVENT_CREATE]==3 && calls[EVENT_RECORD]==3);
    assert(calls[EVENT_WAIT]==3 && calls[EVENT_FREE]==3 && max_pending>=3 && !host_allocations && !events);
    saved.compare=1;saved_collect(&saved,w,lie_qwen_model_weights_config(host));
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    const unsigned kinds[]={HOST_ALLOC,EVENT_CREATE,EVENT_RECORD,EVENT_WAIT,EVENT_FREE,COPY};
    for(unsigned k=0;k<sizeof(kinds)/sizeof(*kinds);++k) {
        w=create(host);failure[kinds[k]]=1;
        assert(lie_cuda_qwen_weights_load_text_direct(w,NULL,plan.total_bytes,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));failure[DRAIN]=calls[DRAIN]+1;
        unsigned held=host_allocations;assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w && host_allocations==held);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    w=create(host);failure[HOST_FREE]=1;assert(lie_cuda_qwen_weights_load_text_direct(w,NULL,plan.total_bytes,&error)==LIE_BACKEND_FAILED && host_allocations);
    memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    for(uint32_t i=0;i<saved.count;++i)free(saved.spans[i].data);
    puts("Actual raw embedding selects original two pinned slots/events and byte-identical resident weights: PASS (HOST ONLY)");
}
static void *wrong_thread(void *arg) {
    lie_cuda_qwen_weights *w=arg;lie_cuda_qwen_weight_state state;
    assert(lie_cuda_qwen_weights_snapshot(w,&state,NULL)==LIE_WRONG_OWNER);
    assert(lie_cuda_qwen_weights_pin(w,NULL)==LIE_WRONG_OWNER && lie_cuda_qwen_weights_close(&w,NULL)==LIE_WRONG_OWNER);return NULL;
}
static lie_cuda_memory *shared_memory(void) {
    lie_cuda_memory_options o={.abi_version=LIE_CUDA_MEMORY_ABI,.struct_bytes=sizeof(o),
        .pool={LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),512,512,256u*1024u*1024u},.metadata_budget_bytes=UINT64_MAX};
    uint64_t bytes;assert(lie_cuda_memory_plan(&o,&bytes,&error)==LIE_OK);o.metadata_budget_bytes=bytes;
    lie_cuda_memory *m=NULL;assert(lie_cuda_memory_create(&o,&m,&error)==LIE_OK);return m;
}
static void shared_weights(lie_qwen_model_weights *host) {
    reset();lie_cuda_memory *m=shared_memory();lie_cuda_qwen_weights *w=NULL,*peer=NULL;
    assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&peer,&error)==LIE_OK && calls[CREATE]==1);
    lie_cuda_memory_status memory;assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pins==2);
    assert(lie_cuda_memory_close(&m,&error)==LIE_INVALID && m);
    for(unsigned group=0;group<4;++group)assert(lie_cuda_qwen_weights_load(w,group,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(peer,1,&error)==LIE_OK);
    lie_cuda_qwen_weight_state a,b;
    assert(lie_cuda_qwen_weights_snapshot(w,&a,&error)==LIE_OK && a.ready);
    assert(lie_cuda_qwen_weights_snapshot(peer,&b,&error)==LIE_OK && !b.ready);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pool.requested_bytes==a.device_bytes+b.device_bytes);
    assert(!calls[FREE] && !calls[DESTROY]); /* Temporary loans stay in the global pool. */
    unsigned raw=calls[ALLOC];assert(lie_cuda_qwen_weights_unload(peer,1,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(peer,1,&error)==LIE_OK && calls[ALLOC]==raw);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w && calls[DESTROY]==0);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pins==1 && memory.pool.requested_bytes==b.device_bytes);
    assert(lie_cuda_qwen_weights_layer(peer,0)==NULL); /* Access still requires its own weight pin. */
    assert(lie_cuda_qwen_weights_pin(peer,&error)==LIE_OK && lie_cuda_qwen_weights_layer(peer,0));
    assert(lie_cuda_qwen_weights_unpin(peer,&error)==LIE_OK && lie_cuda_qwen_weights_close(&peer,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && !memory.pins && !memory.pool.allocated_bytes && memory.pool.reserved_bytes);
    assert(lie_cuda_memory_close(&m,&error)==LIE_OK && calls[DESTROY]==1);reset();
    m=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);
    unsigned before[NCALLS],count[NCALLS];memcpy(before,calls,sizeof(before));
    assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);for(unsigned k=0;k<NCALLS;++k)count[k]=calls[k]-before[k];
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && lie_cuda_memory_close(&m,&error)==LIE_OK);reset();unsigned faults=0;
    const unsigned kinds[]={ALLOC,COPY,DRAIN,EXPAND};
    for(unsigned k=0;k<4;++k)for(unsigned at=1;at<=count[kinds[k]];++at) {
        m=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);failure[kinds[k]]=calls[kinds[k]]+at;
        assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w && !calls[DESTROY]);
        assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && !memory.pins && !memory.pool.allocated_bytes);
        assert(lie_cuda_memory_close(&m,&error)==LIE_OK);reset();++faults;
    }
    printf("Shared weight owner: one queue, cross-owner accounting, retained/reused blocks and %u deferred load faults PASS (HOST STUB ONLY)\n",faults);
}
static void mtp_weights(void) {
    qwen_model_fixture f;qwen_model_fixture_create_mtp(&f);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;
    assert(lie_weight_index_open(f.directory,&idx,&error)==LIE_OK && lie_qwen_model_weights_bind(idx,&f.config,&host,&error)==LIE_OK);
    assert(lie_qwen_model_weights_verify(host,&error)==LIE_OK && lie_qwen_model_weights_groups(host)==5);
    lie_qwen_mtp_weight_view view;assert(lie_qwen_mtp_weights_view(lie_qwen_model_weights_mtp(host),&view,&error)==LIE_OK);
    reset();lie_cuda_qwen_weights *w=create(host);lie_cuda_qwen_weight_state state;
    for(unsigned group=0;group<5;++group)assert(lie_cuda_qwen_weights_load(w,group,&error)==LIE_OK);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(host,&info,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.ready && state.total_groups==5 && state.device_bytes==info.packed_bytes && state.source_bytes==info.payload_bytes);
    assert(!lie_cuda_qwen_weights_mtp(w) && !lie_cuda_qwen_weights_draft(w));assert(lie_cuda_qwen_weights_pin(w,&error)==LIE_OK);
    const lie_cuda_qwen_mtp_weights *m=lie_cuda_qwen_weights_mtp(w);assert(m && m->layer.router.data && m->mixer.up_tiled.words.data);
    const lie_cuda_qwen_draft_weights *draft=lie_cuda_qwen_weights_draft(w);
    const lie_cuda_qwen_global_weights *global=lie_cuda_qwen_weights_global(w);
    assert(draft && global && draft->head.layout.rows==f.config.vocab && draft->ids.bytes==(size_t)f.config.vocab*8);
    assert(draft->head.words.data!=global->head.words.data && draft->head.words.bytes==global->head.words.bytes);
    assert(!memcmp(draft->head.words.data,global->head.words.data,draft->head.words.bytes));
    assert(!memcmp(draft->head.scales.data,global->head.scales.data,draft->head.scales.bytes));
    assert(!memcmp(draft->head.biases.data,global->head.biases.data,draft->head.biases.bytes));
    const unsigned char *idmap=draft->ids.data;
    for(uint32_t i=0;i<f.config.vocab;++i)for(unsigned b=0;b<8;++b)assert(idmap[(size_t)i*8+b]==(b<4?(unsigned char)(i>>(8*b)):0));
    for(unsigned i=0;i<2;++i) {
        assert(m->fc[i].layout.rows==512 && m->fc[i].layout.columns==512 && m->norms[i].bytes==view.norm_bytes[i]);
        const unsigned char *norm=m->norms[i].data;
        for(size_t at=0;at<m->norms[i].bytes;at+=4)assert(norm[at]==0 && norm[at+1]==0 && norm[at+2]==0x80 && norm[at+3]==0x3f);
        assert(m->layer.hc[i].down_tiled.layout.rows==33);
    }
    assert(m->fc[0].words.data!=m->fc[1].words.data && m->norms[0].data!=m->norms[1].data);
    assert(lie_cuda_qwen_weights_unload(w,4,&error)==LIE_INVALID && lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID && w);
    assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK && lie_cuda_qwen_weights_unload(w,4,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && !state.ready && state.loaded_groups==4);
    assert(!lie_cuda_qwen_weights_draft(w));
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK && lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();

    /* Original ordered CUDA queues can hold expansion then the next mixer
     * upload before a drain. Preserve that legal overlap, including failure
     * while expansion is still pending, rather than adding a production wait. */
    w=create(host);assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK && max_pending==2);
    unsigned after_expand=next_copy_after_expand;assert(after_expand>1);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    w=create(host);failure[COPY]=after_expand;
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED && active->count==1);
    memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();

    const unsigned kinds[]={ALLOC,COPY,DRAIN,EXPAND};
    for(unsigned i=0;i<4;++i) {
        w=create(host);failure[kinds[i]]=i==0?2:i==1 || i==2?3:1;
        assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.failed && !state.loaded_groups && !state.source_bytes);
        assert(!lie_cuda_qwen_weights_mtp(w) && !lie_cuda_qwen_weights_draft(w));memset(failure,0,sizeof(failure));
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();
    }
    w=create(host);fail_read=reads+3;assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);fail_read=0;
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    /* Both new upload/drain frontiers retain unpublished partial groups. */
    for(unsigned kind=COPY;kind<=DRAIN;++kind)for(unsigned at=1;at<=2;++at) {
        w=create(host);failure[kind]=at;assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.failed && !state.loaded_groups && !state.source_bytes);
        assert(!lie_cuda_qwen_weights_draft(w));memset(failure,0,sizeof(failure));
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    w=create(host);assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK);failure[FREE]=calls[FREE]+1;
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w);memset(failure,0,sizeof(failure));
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();

    lie_cuda_memory *memory=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,memory,&w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK);lie_cuda_memory_status status;
    lie_qwen_model_weight_group group;assert(lie_qwen_model_weights_group(host,4,&group,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(memory,&status,&error)==LIE_OK && status.pool.requested_bytes==group.packed_bytes);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(memory,&status,&error)==LIE_OK && !status.pins && !status.pool.allocated_bytes);
    assert(lie_cuda_memory_close(&memory,&error)==LIE_OK);reset();
    original_text_loading(host);
    direct_loading(host);
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    puts("Complete MTP/default-draft loader: private/shared queue, exact bytes/ID map, norms, pins, reload and eleven failure/retirement controls PASS (HOST STUB ONLY)");
}
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;
    assert(lie_weight_index_open(f.directory,&idx,&error)==LIE_OK && lie_qwen_model_weights_bind(idx,&f.config,&host,&error)==LIE_OK);
    lie_cuda_qwen_weights *w=NULL;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_INVALID && !w && !streams);
    assert(lie_qwen_model_weights_verify(host,&error)==LIE_OK);reset();w=create(host);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(host,&info,&error)==LIE_OK);lie_cuda_qwen_weight_state st;
    for(unsigned group=0;group<4;++group) { lie_status s=lie_cuda_qwen_weights_load(w,group,&error);if(s!=LIE_OK)fprintf(stderr,"%s\n",error.message);assert(s==LIE_OK); }
    assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && st.ready && st.loaded_groups==4 && st.device_bytes==info.packed_bytes && st.source_bytes==info.payload_bytes && st.peak_staging_bytes==info.staging_bytes);
    assert(!lie_cuda_qwen_weights_global(w));assert(lie_cuda_qwen_weights_pin(w,&error)==LIE_OK && lie_cuda_qwen_weights_pin(w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_global(w) && lie_cuda_qwen_weights_layer(w,0) && lie_cuda_qwen_weights_layer(w,1) && lie_cuda_qwen_weights_ple(w,0));
    const lie_cuda_qwen_hc_weights *mix=&lie_cuda_qwen_weights_global(w)->mixer;
    assert(mix->down_tiled.words.data && mix->up_tiled.words.data);
    assert(mix->down_tiled.words.data!=mix->down.words.data && mix->up_tiled.words.data!=mix->up.words.data);
    assert(mix->up_tiled.layout.columns==mix->up.layout.columns && mix->up_tiled.layout.rows==mix->up.layout.rows);
    assert(mix->down_tiled.layout.padded_rows==64 && mix->down.layout.padded_rows==128);
    for(unsigned layer=0;layer<2;++layer)for(unsigned h=0;h<2;++h) {
        const lie_cuda_qwen_hc_weights *pair=&lie_cuda_qwen_weights_layer(w,layer)->hc[h];
        assert(pair->down_tiled.words.data && pair->up_tiled.words.data);
        assert(pair->down_tiled.words.data!=pair->down.words.data && pair->up_tiled.words.data!=pair->up.words.data);
        assert(pair->down_tiled.scales.bytes==pair->down_tiled.biases.bytes);
    }
    assert(!lie_cuda_qwen_weights_layer(w,2) && !lie_cuda_qwen_weights_ple(w,1));
    assert(lie_cuda_qwen_weights_load(w,0,&error)==LIE_INVALID && lie_cuda_qwen_weights_unload(w,0,&error)==LIE_INVALID && lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID);
    assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK);assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID);assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK);
    pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_thread,w));assert(!pthread_join(thread,NULL));device=1;
    assert(!lie_cuda_qwen_weights_global(w) && lie_cuda_qwen_weights_close(&w,&error)==LIE_WRONG_OWNER);device=0;
    for(unsigned group=0;group<4;++group)assert(lie_cuda_qwen_weights_unload(w,group,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && !st.device_bytes && !st.ready && !st.loaded_groups);
    assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK && lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();
    /* Both budgets refuse before source access or device allocation. */
    for(unsigned k=0;k<2;++k) {
        lie_cuda_qwen_weight_options small=budgets;if(k)small.staging_budget_bytes=1;else small.device_budget_bytes=1;
        assert(lie_cuda_qwen_weights_create(host,&small,&w,&error)==LIE_OK);size_t before=reads;
        assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_RESOURCE_LIMIT && reads==before && !allocations);
        assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && !st.failed && !st.peak_staging_bytes && !st.device_bytes);
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    /* Determine actual call counts, then interrupt every boundary of a decoder
     * load, including the delayed shared-gate kernel and temporary free. */
    w=create(host);assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);unsigned counts[NCALLS];memcpy(counts,calls,sizeof(counts));
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();unsigned cases=0;
    for(unsigned kind=ALLOC;kind<=EXPAND;++kind)for(unsigned at=1;at<=counts[kind];++at) {
        w=create(host);failure[kind]=at;assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && st.failed && !st.ready && !st.loaded_groups && !st.source_bytes);
        assert(!lie_cuda_qwen_weights_layer(w,0) && lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();++cases;
    }
    for(unsigned kind=DRAIN;kind<=DESTROY;++kind) { /* close retains retryable retirement handle */
        if(kind==COPY)continue;
        w=create(host);assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);failure[kind]=calls[kind]+1;
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();++cases;
    }
    w=create(host);fail_read=reads+2;assert(lie_cuda_qwen_weights_load(w,0,&error)==LIE_BACKEND_FAILED);fail_read=0;assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    failure[CREATE]=1;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_BACKEND_FAILED && !w);reset();
    shared_weights(host);
    original_text_loading(host);
    cold_loading(host);
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    mtp_weights();
    printf("Weight owner deferred transfers, pins, budgets and %u runtime failure boundaries: PASS (CPU STUB ONLY)\n",cases);return 0;
}
