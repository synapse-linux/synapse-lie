/* SPDX-License-Identifier: MIT */
/* Actual synthetic sparse table I/O, fake device boundary; no model forward. */
#include "lie/cuda_qwen_execution.h"
#include "lie/qwen_ple_host.h"
#include "qwen_model_fixture.h"
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>
static lie_error error;static pthread_t creator;
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static uint64_t gated_ids[128];static uint32_t gated_count,opened;static int started;
static atomic_uint gather_calls,track_gate,fail_gate;static uint32_t trace_history;
static const int32_t *trace_next;static uint32_t trace_next_rows;
static unsigned char trace_raw[8192];static size_t trace_raw_bytes;static uint32_t trace_columns;
static lie_execution_prompt_window provider;
static lie_status traced_begin(void *context,const int32_t *ids,uint32_t rows,uint32_t mode,const int32_t *next,uint32_t next_rows,uint64_t *ticket,uint32_t *accepted,lie_error *e) {
    trace_next=next;trace_next_rows=next_rows;
    lie_status r=provider.begin(context,ids,rows,mode,next,next_rows,ticket,accepted,e);
    trace_next=NULL;trace_next_rows=0;return r;
}
static lie_status gather_gate(const uint64_t *ids,uint32_t count,lie_error *e) {
    assert(!pthread_equal(creator,pthread_self()));atomic_fetch_add(&gather_calls,1);
    if(atomic_load(&track_gate) && count==gated_count && !memcmp(ids,gated_ids,(size_t)count*8)) {
        uint64_t one=1;assert(write(started,&one,8)==8);assert(!pthread_mutex_lock(&mutex));
        while(!opened)assert(!pthread_cond_wait(&changed,&mutex));
        assert(!pthread_mutex_unlock(&mutex));
        if(atomic_exchange(&fail_gate,0)) { strcpy(e->message,"Synthetic anticipated read failure");return LIE_BACKEND_FAILED; }
    }
    return LIE_OK;
}
lie_status __real_lie_qwen_ple_host_gather(const lie_qwen_ple_host *,const uint64_t *,uint32_t,void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
lie_status __wrap_lie_qwen_ple_host_gather(const lie_qwen_ple_host *w,const uint64_t *ids,uint32_t count,void *out,size_t out_bytes,void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *batch,lie_error *e) {
    lie_status r=gather_gate(ids,count,e);return r==LIE_OK?__real_lie_qwen_ple_host_gather(w,ids,count,out,out_bytes,scratch,scratch_bytes,stats,batch,e):r;
}
lie_status __real_lie_qwen_ple_ssd_gather(const lie_qwen_ple_ssd *,const uint64_t *,uint32_t,void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
lie_status __wrap_lie_qwen_ple_ssd_gather(const lie_qwen_ple_ssd *w,const uint64_t *ids,uint32_t count,void *out,size_t out_bytes,void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *batch,lie_error *e) {
    lie_status r=gather_gate(ids,count,e);return r==LIE_OK?__real_lie_qwen_ple_ssd_gather(w,ids,count,out,out_bytes,scratch,scratch_bytes,stats,batch,e):r;
}
lie_status __real_lie_qwen_ngram_history(const lie_qwen_ngram *,const int32_t *,const int32_t *,uint32_t,int32_t *,lie_error *);
static void ints(const int32_t *p,uint32_t n) { putchar('[');for(uint32_t i=0;i<n;++i)printf("%s%d",i?",":"",p[i]);putchar(']'); }
static void hex(const void *data,size_t bytes) { const unsigned char *p=data;putchar('"');for(size_t i=0;i<bytes;++i)printf("%02x",p[i]);putchar('"'); }
lie_status __real_lie_qwen_ple_pipeline_observe(lie_qwen_ple_pipeline *,lie_qwen_ple_pipeline_ticket,lie_qwen_ple_pipeline_result *,lie_error *);
lie_status __wrap_lie_qwen_ple_pipeline_observe(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_qwen_ple_pipeline_result *out,lie_error *e) {
    lie_status r=__real_lie_qwen_ple_pipeline_observe(p,t,out,e);
    if(trace_history && r==LIE_OK && out->ready && out->status==LIE_OK && !out->cancelled) {
        assert(out->bytes<=sizeof(trace_raw));memcpy(trace_raw,out->data,out->bytes);trace_raw_bytes=out->bytes;
    }
    return r;
}
lie_status __real_lie_cuda_qwen_graph_step(lie_cuda_qwen_graph *,const void *,size_t,lie_cuda_qwen_graph_next *,lie_error *);
lie_status __wrap_lie_cuda_qwen_graph_step(lie_cuda_qwen_graph *g,const void *data,size_t bytes,lie_cuda_qwen_graph_next *out,lie_error *e) {
    if(trace_history && data) {
        assert(bytes==trace_raw_bytes && !memcmp(data,trace_raw,bytes));
        printf("{\"scope\":\"ple-host-staging\",\"columns\":%u,\"raw\":",trace_columns);hex(trace_raw,bytes);fputs(",\"pinned\":",stdout);hex(data,bytes);puts("}");
    }
    return __real_lie_cuda_qwen_graph_step(g,data,bytes,out,e);
}
lie_status __wrap_lie_qwen_ngram_history(const lie_qwen_ngram *n,const int32_t *history,const int32_t *tokens,uint32_t count,int32_t *out,lie_error *e) {
    lie_status r=__real_lie_qwen_ngram_history(n,history,tokens,count,out,e);
    if(trace_history && r==LIE_OK) {
        lie_qwen_ngram_info info;assert(lie_qwen_ngram_get_info(n,&info,e)==LIE_OK);
        fputs("{\"scope\":\"ple-predictive-history-host\",\"history\":",stdout);ints(history,info.n-1);
        fputs(",\"current\":",stdout);ints(tokens,count);fputs(",\"predicted\":",stdout);ints(out,info.n-1);
        fputs(",\"next\":",stdout);ints(trace_next,trace_next_rows);printf(",\"ngram_size\":%u,\"prefill_rows\":7}\n",info.n);
    }
    return r;
}
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"PLE: %s (%u)\n",error.message,(unsigned)r);assert(r==LIE_OK); }
static void readable(int fd) { struct pollfd f={fd,POLLIN,0};int n;do { n=poll(&f,1,5000); }while(n<0 && errno==EINTR);assert(n==1 && (f.revents&POLLIN)); }
static void drain(lie_io *q,lie_wake *wake) { lie_wake_events events;ok(lie_wake_drain(wake,&events,&error));assert(lie_io_drain(q)==LIE_IO_OK); }
static lie_qwen_ple_pipeline_state snapshot(lie_qwen_ple_pipeline *p) { lie_qwen_ple_pipeline_state s;ok(lie_qwen_ple_pipeline_snapshot(p,&s,&error));return s; }
static void open_gate(void) { assert(!pthread_mutex_lock(&mutex));opened=1;assert(!pthread_cond_broadcast(&changed));assert(!pthread_mutex_unlock(&mutex)); }
static void close_pipeline(lie_qwen_ple_pipeline **p,lie_io *q,lie_wake *wake) {
    while(*p) { drain(q,wake);lie_status r=lie_qwen_ple_pipeline_close(p,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID);readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
}
static lie_qwen_ple_pipeline_result result(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_io *q,lie_wake *wake) {
    lie_qwen_ple_pipeline_result r;
    for(;;) { drain(q,wake);ok(lie_qwen_ple_pipeline_observe(p,t,&r,&error));if(r.ready)return r;readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
}
static lie_io *queue(lie_wake *wake) { lie_io *q=NULL;lie_io_options o={4,sizeof(lie_qwen_ple_read),1024*1024,4};assert(lie_io_create_notified(&o,wake,&q)==LIE_IO_OK);return q; }
static lie_qwen_ple_pipeline *pipeline(const lie_qwen_model_weights *h,lie_io *q,lie_wake *w) {
    lie_qwen_ple_pipeline_options o={7,4,16,UINT64_MAX};lie_qwen_ple_pipeline_sizes z;ok(lie_qwen_ple_pipeline_plan_storage(h,&o,LIE_QWEN_PLE_SSD,0,&z,&error));o.host_budget_bytes=z.total_bytes;
    uint32_t mapped=0,ssd=0;for(uint32_t i=0;i<z.tables;++i)if(lie_qwen_ple_weights_table_bits(lie_qwen_model_weights_ple(h,i))==16)++mapped;else ++ssd;
    uint32_t helpers=o.gather_workers-1;
    uint32_t expected_workers=z.tables+mapped*helpers+(ssd?helpers:0);
    assert(z.tables==lie_qwen_model_weights_config(h)->ple_count && z.background_workers==expected_workers && z.worker_stack_bytes==(uint64_t)z.background_workers*LIE_IO_WORKER_STACK_BYTES);
    lie_qwen_ple_pipeline *refused=NULL;o.host_budget_bytes=z.total_bytes-1;
    assert(lie_qwen_ple_pipeline_create_storage(h,q,w,&o,LIE_QWEN_PLE_SSD,0,&refused,&error)==LIE_RESOURCE_LIMIT && !refused);o.host_budget_bytes=z.total_bytes;
    lie_qwen_ple_pipeline *p=NULL;ok(lie_qwen_ple_pipeline_create_storage(h,q,w,&o,LIE_QWEN_PLE_SSD,0,&p,&error));return p;
}
static void raw_tables(const lie_qwen_model_weights *h,lie_io *q,lie_wake *wake) {
    lie_qwen_ple_pipeline *p=pipeline(h,q,wake);const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(h,0);const lie_qwen_ngram *ngram=lie_qwen_ple_weights_ngram(w);
    int32_t history[]={99,99},tokens[]={1,2,99,4,5,6,7};lie_qwen_ngram_info info;ok(lie_qwen_ngram_get_info(ngram,&info,&error));uint64_t ids[128];uint32_t count=7*info.heads;assert(count<=128);
    ok(lie_qwen_ngram_ids(ngram,history,tokens,7,ids,count,&error));lie_affine4_layout shape;size_t scratch_bytes;ok(lie_qwen_ple_weights_gather_layout(w,count,&shape,&scratch_bytes,&error));
    void *gold=calloc(1,shape.bytes),*scratch=calloc(1,scratch_bytes);assert(gold && scratch);lie_affine4_gather_stats stats;
    ok(lie_qwen_ple_weights_gather(w,ids,count,gold,shape.bytes,scratch,scratch_bytes,&stats,&error));
    unsigned before=atomic_load(&gather_calls);uint32_t accepted;ok(lie_qwen_ple_pipeline_prefetch(p,0,ids,count,&accepted,&error));assert(accepted==1);
    ok(lie_qwen_ple_pipeline_prefetch(p,0,ids,count,&accepted,&error));assert(accepted==1);
    lie_qwen_ple_pipeline_ticket t;ok(lie_qwen_ple_pipeline_gather(p,0,ids,count,&t,&accepted,&error));assert(accepted==1);
    ok(lie_qwen_ple_pipeline_pin(p,h,q,7,&error));ok(lie_qwen_ple_pipeline_pin(p,h,q,7,&error));assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && !snapshot(p).stopping);
    ok(lie_qwen_ple_pipeline_unpin(p,&error));ok(lie_qwen_ple_pipeline_unpin(p,&error));assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && !snapshot(p).stopping);
    lie_qwen_ple_pipeline_result out=result(p,t,q,wake);assert(out.status==LIE_OK && !out.cancelled && out.bytes==shape.bytes && !memcmp(gold,out.data,shape.bytes));
    assert(atomic_load(&gather_calls)==before+1 && out.stats.source_bytes==stats.source_bytes && out.stats.staged_bytes==stats.staged_bytes && out.stats.unique_rows==stats.unique_rows);
    ok(lie_qwen_ple_pipeline_release(p,t,&error));ok(lie_qwen_ple_pipeline_gather(p,0,ids,count,&t,&accepted,&error));assert(accepted==1);
    out=result(p,t,q,wake);assert(out.status==LIE_OK && !memcmp(gold,out.data,shape.bytes));ok(lie_qwen_ple_pipeline_release(p,t,&error));
    lie_qwen_ple_pipeline_state s=snapshot(p);assert(s.hits==1 && s.misses==1 && s.duplicates==1 && s.source_bytes==stats.source_bytes*2 && s.staged_bytes==stats.staged_bytes*2);
    lie_qwen_ple_pipeline_ticket loans[4];
    for(uint32_t i=0;i<4;++i) {
        ok(lie_qwen_ple_pipeline_gather(p,0,ids,count,&loans[i],&accepted,&error));assert(accepted==1);
        out=result(p,loans[i],q,wake);assert(out.status==LIE_OK && !memcmp(gold,out.data,shape.bytes));
    }
    assert(snapshot(p).consumers==4);ok(lie_qwen_ple_pipeline_admit(p,0,&accepted,&error));assert(!accepted);
    lie_qwen_ple_pipeline_ticket sentinel={0};t=sentinel;
    ok(lie_qwen_ple_pipeline_gather(p,0,ids,count,&t,&accepted,&error));assert(!accepted && !memcmp(&t,&sentinel,sizeof(t)) && snapshot(p).consumers==4);
    assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && !snapshot(p).stopping);
    ok(lie_qwen_ple_pipeline_release(p,loans[0],&error));ok(lie_qwen_ple_pipeline_admit(p,1,&accepted,&error));assert(!accepted);
    ok(lie_qwen_ple_pipeline_admit(p,0,&accepted,&error));assert(accepted==1);
    for(uint32_t i=1;i<4;++i)ok(lie_qwen_ple_pipeline_release(p,loans[i],&error));
    free(gold);free(scratch);close_pipeline(&p,q,wake);
}
static void storage_routes(const lie_qwen_model_weights *h,lie_io *q,lie_wake *wake) {
    const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(h,0);lie_qwen_ngram_info info;
    ok(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&info,&error));
    uint64_t ids[128]={0};assert(info.heads<=128);lie_affine4_layout raw;size_t scratch_bytes;
    ok(lie_qwen_ple_weights_gather_layout(w,info.heads,&raw,&scratch_bytes,&error));
    void *gold=malloc(raw.bytes),*scratch=malloc(scratch_bytes);assert(gold && scratch);
    ok(lie_qwen_ple_weights_gather(w,ids,info.heads,gold,raw.bytes,scratch,scratch_bytes,NULL,&error));
    for(unsigned ssd=0;ssd<2;++ssd) {
        lie_qwen_ple_pipeline_options o={7,4,16,UINT64_MAX};lie_qwen_ple_pipeline *p=NULL;
        if(ssd) {
            lie_qwen_ple_startup_sizes z;ok(lie_qwen_ple_pipeline_startup_plan_storage(h,LIE_QWEN_PLE_SSD,&z,&error));
            assert(z.tables && !z.total_bytes && !z.source_bytes && !z.readers);
            ok(lie_qwen_ple_pipeline_create_storage(h,q,wake,&o,LIE_QWEN_PLE_SSD,1,&p,&error));
            assert(lie_qwen_ple_pipeline_startup_ready(p,&error)==LIE_INVALID);
            ok(lie_qwen_ple_pipeline_startup_enable(p,0,&error));ok(lie_qwen_ple_pipeline_startup_bind_deferred(p,h,&error));
            unsigned before=atomic_load(&gather_calls);
            for(uint32_t i=0;i<z.tables;++i) {ok(lie_qwen_ple_pipeline_startup_map(p,i,&error));ok(lie_qwen_ple_pipeline_startup_start(p,i,&error));}
            ok(lie_qwen_ple_pipeline_startup_seal(p,1,&error));uint32_t ready=0;ok(lie_qwen_ple_pipeline_startup_poll(p,&ready,&error));assert(ready);
            ok(lie_qwen_ple_pipeline_startup_ready(p,&error));ok(lie_qwen_ple_pipeline_startup_lock(p,0,0,&error));
            lie_qwen_ple_startup_state state;ok(lie_qwen_ple_pipeline_startup_snapshot(p,&state,&error));
            assert(state.complete==z.tables && !state.source_bytes && !state.live_scratch_bytes && atomic_load(&gather_calls)==before);
            uint64_t mapped=1;ok(lie_qwen_ple_pipeline_mapping_snapshot(p,&mapped,&error));assert(!mapped);
        } else ok(lie_qwen_ple_pipeline_create(h,q,wake,&o,&p,&error));
        assert(lie_qwen_ple_pipeline_storage(p)==(ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED));
        uint32_t accepted=0;unsigned before=atomic_load(&gather_calls);
        if(!ssd) {
            ok(lie_qwen_ple_pipeline_prefetch(p,0,ids,info.heads,&accepted,&error));assert(accepted);
            assert(!snapshot(p).submitted && !snapshot(p).cached && atomic_load(&gather_calls)==before);
        }
        lie_qwen_ple_pipeline_ticket ticket;ok(lie_qwen_ple_pipeline_gather(p,0,ids,info.heads,&ticket,&accepted,&error));assert(accepted);
        lie_qwen_ple_pipeline_result out=result(p,ticket,q,wake);
        assert(out.status==LIE_OK && out.bytes==raw.bytes && !memcmp(out.data,gold,raw.bytes));
        assert(atomic_load(&gather_calls)==before+1 && !snapshot(p).hits);
        ok(lie_qwen_ple_pipeline_release(p,ticket,&error));close_pipeline(&p,q,wake);
    }
    free(gold);free(scratch);
}
static void generation(const lie_qwen_model_weights *h,lie_cuda_qwen_weights *weights,lie_io *q,lie_wake *wake,uint32_t mode,uint32_t dynamic) {
    const int32_t prompt[]={7,6,5,99,3,4,1,2,99,8,9,4,7,6,1,2,5,6};lie_qwen_ple_pipeline *p=pipeline(h,q,wake);
    lie_qwen_ngram_info info;const lie_qwen_ngram *ngram=lie_qwen_ple_weights_ngram(lie_qwen_model_weights_ple(h,0));ok(lie_qwen_ngram_get_info(ngram,&info,&error));
    int32_t first_next_history[]={4,1};gated_count=7*info.heads;assert(gated_count<=128);ok(lie_qwen_ngram_ids(ngram,first_next_history,prompt+7,7,gated_ids,gated_count,&error));
    opened=0;atomic_store(&track_gate,1);atomic_store(&fail_gate,mode==2);
    started=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);assert(started>=0);
    lie_cuda_qwen_session_options options={64,7,8,10,UINT64_MAX,UINT64_MAX,UINT64_MAX};lie_cuda_qwen_session_sizes sizes;
    ok(dynamic?lie_cuda_qwen_session_ahead_dynamic_plan_reserved(h,&options,7,&sizes,&error):lie_cuda_qwen_session_ahead_plan_reserved(h,&options,7,&sizes,&error));
    options.device_budget_bytes=sizes.device_bytes;options.pinned_budget_bytes=sizes.pinned_bytes;options.host_budget_bytes=sizes.host_bytes;
    lie_cuda_qwen_execution *owner=NULL;lie_execution x;lie_execution_prompt_window window;lie_execution_admission admission;
    ok(dynamic?lie_cuda_qwen_execution_ahead_dynamic_create_reserved(weights,q,p,&options,7,&owner,&x,&window,&admission,&error):
        lie_cuda_qwen_execution_ahead_create_reserved(weights,q,p,&options,7,&owner,&x,&window,&error));assert(snapshot(p).borrowers==1 && x.capacity==64);
    provider=window;window.begin=traced_begin;
    lie_generator_options go={.sampling={1234,0,.95,20},.max_tokens=3,.memory_budget_bytes=65536};lie_flow *flow=NULL;lie_flow_options fo={1,sizeof(lie_generator_token),65536};assert(lie_flow_create(&fo,&flow)==LIE_FLOW_OK);
    extern unsigned session_test_cache_checks;unsigned checks_before=session_test_cache_checks;
    lie_generator *g=NULL;ok(dynamic?lie_generator_create_admitted(&x,&window,&admission,prompt,18,&go,flow,&g,&error):lie_generator_create_window(&x,&window,prompt,18,&go,flow,&g,&error));
    ok(lie_generator_advance(g,&error));assert(session_test_cache_checks==checks_before);
    assert(lie_generator_read_wake(g)==wake && lie_flow_request(flow,3)==LIE_FLOW_OK);
    lie_generator_state state={0};uint32_t opened_once=0,cancel_sent=0,delivered=0;trace_columns=info.head_dim;trace_history=mode==0 && !dynamic;
    for(uint32_t loops=0;loops<2000;++loops) {
        drain(q,wake);ok(lie_generator_advance(g,&error));ok(lie_generator_snapshot(g,&state,&error));
        if(!opened_once && state.phase==LIE_GENERATOR_WAIT_IO) {
            readable(started);uint64_t count;assert(read(started,&count,8)==8 && count==1);
            assert(snapshot(p).consumers>=1 && lie_generator_fd(g,3)==lie_wake_fd(wake,LIE_WAKE_NOTICE));
            opened_once=1;open_gate();
        }
        if(mode==1 && opened_once && !cancel_sent && state.prefilled==7) {assert(lie_flow_cancel(flow)==LIE_FLOW_OK);cancel_sent=1;}
        assert(lie_flow_drain(flow,LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);
        for(;;) {
            lie_flow_event out;lie_flow_status r=lie_flow_next(flow,&out);if(r==LIE_FLOW_WOULD_BLOCK)break;assert(r==LIE_FLOW_OK);
            if(out.end!=LIE_FLOW_ACTIVE)break;
            assert(out.bytes==sizeof(lie_generator_token));lie_generator_token token;memcpy(&token,out.data,sizeof(token));assert(token.token==0 && token.ordinal==delivered++);assert(lie_flow_release(flow,out.ticket)==LIE_FLOW_OK);
        }
        if(state.phase==LIE_GENERATOR_DONE)break;
        if(state.phase==LIE_GENERATOR_RUNNABLE || state.phase==LIE_GENERATOR_WAIT_CREDIT)continue;
        struct pollfd fds[4];nfds_t n=0;for(unsigned i=0;i<4;++i) { int fd=lie_generator_fd(g,i);if(fd>=0)fds[n++]=(struct pollfd){fd,POLLIN,0}; }
        assert(n);int r;do { r=poll(fds,n,5000); }while(r<0 && errno==EINTR);
        if(r<=0) {lie_qwen_ple_pipeline_state ps=snapshot(p);fprintf(stderr,"generation timeout mode=%u phase=%u prefilled=%u position=%u out=%u finish=%u calls=%u pipe pending/ready/borrowers/consumers=%u/%u/%u/%u error=%s\n",mode,(unsigned)state.phase,state.prefilled,state.position,state.output_tokens,(unsigned)state.finish,atomic_load(&gather_calls),ps.pending,ps.ready,ps.borrowers,ps.consumers,state.error.message);abort();}
    }
    trace_history=0;atomic_store(&track_gate,0);assert(opened_once && state.phase==LIE_GENERATOR_DONE);
    if(mode==0)assert(state.outcome==LIE_OK && delivered==3 && state.prefilled==18 && state.position==20 && snapshot(p).hits==2);
    else {
        if(!(state.outcome==(mode==1?LIE_CANCELLED:LIE_BACKEND_FAILED) && !delivered && state.position==7 && state.prefilled==7))
            fprintf(stderr,"generation terminal mismatch mode=%u outcome=%u phase=%u position=%u prefilled=%u delivered=%u message=%s\n",mode,(unsigned)state.outcome,(unsigned)state.phase,state.position,state.prefilled,delivered,state.error.message);
        assert(state.outcome==(mode==1?LIE_CANCELLED:LIE_BACKEND_FAILED) && !delivered && state.position==7 && state.prefilled==7);
    }
    if(dynamic)assert(session_test_cache_checks==checks_before+(mode==0?2u:1u));
    ok(lie_generator_close(&g,&error));assert(lie_flow_destroy(&flow)==LIE_FLOW_OK);ok(lie_cuda_qwen_execution_close(&owner,&error));assert(!snapshot(p).borrowers && !snapshot(p).consumers);
    close_pipeline(&p,q,wake);close(started);
}
static void dynamic_room(const lie_qwen_model_weights *h,lie_cuda_qwen_weights *weights,lie_io *q,lie_wake *wake) {
    extern unsigned session_test_cache_checks,session_test_cache_grows,session_test_cache_needed[8192];
    const uint32_t prompt_rows=8184;int32_t *prompt=calloc(prompt_rows,sizeof(*prompt));assert(prompt);
    for(uint32_t i=0;i<prompt_rows;++i)prompt[i]=(int32_t)(i%17+1);
    lie_qwen_ple_pipeline *p=NULL;lie_qwen_ple_pipeline_options po={33,4,1,SIZE_MAX};ok(lie_qwen_ple_pipeline_create(h,q,wake,&po,&p,&error));
    lie_cuda_qwen_session_options o={8192,33,8,10,UINT64_MAX,UINT64_MAX,UINT64_MAX};lie_cuda_qwen_session_sizes z;
    ok(lie_cuda_qwen_session_ahead_dynamic_plan_reserved(h,&o,7,&z,&error));o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;o.host_budget_bytes=z.host_bytes;
    lie_cuda_qwen_execution *owner=NULL;lie_execution x;lie_execution_prompt_window window;lie_execution_admission admission;
    ok(lie_cuda_qwen_execution_ahead_dynamic_create_reserved(weights,q,p,&o,7,&owner,&x,&window,&admission,&error));
    lie_cuda_qwen_cache_status cache;ok(lie_cuda_qwen_execution_cache_snapshot(owner,&cache,&error));assert(cache.capacity==256 && cache.limit==8199 && !cache.version);
    lie_flow *flow=NULL;lie_flow_options fo={1,sizeof(lie_generator_token),65536};assert(lie_flow_create(&fo,&flow)==LIE_FLOW_OK);
    lie_generator_options go={.sampling={1234,0,.95,20},.max_tokens=3,.memory_budget_bytes=65536};lie_generator *g=NULL;
    unsigned checks=session_test_cache_checks,grows=session_test_cache_grows;
    assert(admission.prepare(x.context,0,3,&error)==LIE_INVALID && session_test_cache_checks==checks);
    assert(admission.prepare(x.context,8192,1,&error)==LIE_INVALID && session_test_cache_checks==checks);
    uint64_t early_ticket=0;uint32_t early_accepted=0;
    assert(window.begin(x.context,prompt,33,LIE_EXECUTION_PREFILL_STATE,NULL,0,&early_ticket,&early_accepted,&error)==LIE_INVALID && !early_ticket && session_test_cache_checks==checks);
    lie_execution_state empty;ok(x.snapshot(x.context,&empty,&error));assert(empty.phase==LIE_EXECUTION_IDLE && !empty.position && !empty.rows);
    ok(lie_generator_create_admitted(&x,&window,&admission,prompt,prompt_rows,&go,flow,&g,&error));ok(lie_generator_advance(g,&error));
    assert(session_test_cache_checks==checks && session_test_cache_grows==grows);assert(lie_flow_request(flow,3)==LIE_FLOW_OK);
    lie_generator_state state={0};unsigned delivered=0;
    for(unsigned loop=0;loop<20000;++loop) {
        drain(q,wake);ok(lie_generator_advance(g,&error));ok(lie_generator_snapshot(g,&state,&error));
        if(!state.prefilled) { ok(lie_cuda_qwen_execution_cache_snapshot(owner,&cache,&error));assert(cache.capacity==8192 && cache.version==1 && session_test_cache_checks==checks+1); }
        assert(lie_flow_drain(flow,LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);
        for(;;) { lie_flow_event out;lie_flow_status r=lie_flow_next(flow,&out);if(r==LIE_FLOW_WOULD_BLOCK)break;assert(r==LIE_FLOW_OK);if(out.end!=LIE_FLOW_ACTIVE)break;assert(out.bytes==sizeof(lie_generator_token));lie_generator_token token;memcpy(&token,out.data,sizeof(token));assert(token.token==0 && token.position==prompt_rows+delivered && token.ordinal==delivered++);assert(lie_flow_release(flow,out.ticket)==LIE_FLOW_OK); }
        if(state.phase==LIE_GENERATOR_DONE)break;
        if(state.phase==LIE_GENERATOR_RUNNABLE || state.phase==LIE_GENERATOR_WAIT_CREDIT)continue;
        struct pollfd fds[4];nfds_t n=0;for(unsigned i=0;i<4;++i) { int fd=lie_generator_fd(g,i);if(fd>=0)fds[n++]=(struct pollfd){fd,POLLIN,0}; }assert(n);int r;do { r=poll(fds,n,5000); }while(r<0 && errno==EINTR);assert(r>0);
    }
    assert(state.phase==LIE_GENERATOR_DONE && state.outcome==LIE_OK && state.prefilled==prompt_rows && state.position==prompt_rows+2 && delivered==3);
    assert(session_test_cache_checks==checks+2 && session_test_cache_grows==grows+2);
    assert(session_test_cache_needed[checks]==8192 && session_test_cache_needed[checks+1]==8193);
    ok(lie_cuda_qwen_execution_cache_snapshot(owner,&cache,&error));assert(cache.capacity==8199 && cache.version==2);
    printf("{\"scope\":\"dynamic-admission\",\"logical_limit\":8192,\"physical_limit\":8199,\"prompt_tokens\":%u,\"outputs\":3,\"chunk\":33,\"needed\":[%u,%u],\"resized\":[8192,%u],\"version\":%llu}\n",prompt_rows,session_test_cache_needed[checks],session_test_cache_needed[checks+1],cache.capacity,(unsigned long long)cache.version);
    ok(lie_generator_close(&g,&error));assert(lie_flow_destroy(&flow)==LIE_FLOW_OK);ok(lie_cuda_qwen_execution_close(&owner,&error));close_pipeline(&p,q,wake);free(prompt);
    puts("Dynamic original session: whole8184 prompt before first33-row piece, no chunk growth or extra first-decode check, later round8193 with clipped8199 growth PASS (HOST/STUB ONLY)");
}
static void reusable_generation(const lie_qwen_model_weights *h,lie_cuda_qwen_weights *weights,lie_io *q,lie_wake *wake) {
    extern unsigned session_test_state_creates;
    unsigned creates=session_test_state_creates;
    lie_qwen_ple_pipeline *p=NULL;lie_qwen_ple_pipeline_options po={33,4,1,SIZE_MAX};ok(lie_qwen_ple_pipeline_create(h,q,wake,&po,&p,&error));
    lie_cuda_qwen_session_options o={8192,33,8,10,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_qwen_execution *owner=NULL;lie_execution x;lie_execution_prompt_window window;lie_execution_admission admission;
    ok(lie_cuda_qwen_execution_ahead_reusable_create_reserved(weights,q,p,&o,7,&owner,&x,&window,&admission,&error));
    lie_cuda_qwen_cache_status cache;int32_t prompt[257]={0};uint64_t preceding_generation=0;
    for(unsigned trial=0;trial<3;++trial) {
        lie_execution before=x;lie_execution_prompt_window previous=window;lie_execution_admission saved=admission;
        assert(lie_cuda_qwen_execution_rebind(owner,&x,&window,&admission,&error)==LIE_INVALID);
        assert(!memcmp(&x,&before,sizeof(x)) && !memcmp(&window,&previous,sizeof(window)) && !memcmp(&admission,&saved,sizeof(admission)));
        lie_generator_options go={.sampling={1234,0,.95,20},.max_tokens=3,.memory_budget_bytes=65536};lie_generator *g=NULL;
        lie_flow *flow=NULL;lie_flow_options fo={1,sizeof(lie_generator_token),65536};assert(lie_flow_create(&fo,&flow)==LIE_FLOW_OK);
        ok(lie_generator_create_admitted(&x,&window,&admission,prompt,257,&go,flow,&g,&error));
        if(trial==2)assert(lie_flow_cancel(flow)==LIE_FLOW_OK);
        else assert(lie_flow_request(flow,3)==LIE_FLOW_OK);
        lie_generator_state st={0};unsigned delivered=0,cancelled=0;
        for(unsigned loop=0;loop<20000;++loop) {
            drain(q,wake);ok(lie_generator_advance(g,&error));ok(lie_generator_snapshot(g,&st,&error));
            if(trial==1 && st.active && !cancelled) { assert(lie_flow_cancel(flow)==LIE_FLOW_OK);cancelled=1; }
            assert(lie_flow_drain(flow,LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);
            for(;;) {
                lie_flow_event out;lie_flow_status r=lie_flow_next(flow,&out);if(r==LIE_FLOW_WOULD_BLOCK)break;assert(r==LIE_FLOW_OK);
                if(out.end!=LIE_FLOW_ACTIVE)break;
                lie_generator_token token;memcpy(&token,out.data,sizeof(token));assert(token.token==0 && token.ordinal==delivered++);
                assert(lie_flow_release(flow,out.ticket)==LIE_FLOW_OK);
            }
            if(st.phase==LIE_GENERATOR_DONE)break;
            if(st.phase==LIE_GENERATOR_RUNNABLE || st.phase==LIE_GENERATOR_WAIT_CREDIT)continue;
            struct pollfd fds[4];nfds_t n=0;for(unsigned i=0;i<4;++i) { int fd=lie_generator_fd(g,i);if(fd>=0)fds[n++]=(struct pollfd){fd,POLLIN,0}; }
            assert(n);int r;do { r=poll(fds,n,5000); }while(r<0 && errno==EINTR);assert(r>0);
        }
        assert(st.phase==LIE_GENERATOR_DONE && (trial?st.outcome==LIE_CANCELLED:st.outcome==LIE_OK));
        assert(trial?delivered==0:delivered==3);
        uint32_t done=0;lie_execution_phase wait;ok(x.retire(x.context,&done,&wait,&error));assert(done);
        lie_execution_state empty;ok(x.snapshot(x.context,&empty,&error));assert(empty.phase==LIE_EXECUTION_RETIRED);
        ok(lie_cuda_qwen_execution_cache_snapshot(owner,&cache,&error));assert(cache.capacity==256 && cache.version==(trial?4:2));
        lie_cuda_qwen_cache_status unchanged;ok(lie_cuda_qwen_execution_cache_snapshot(owner,&unchanged,&error));assert(unchanged.version==cache.version);
        ok(lie_generator_close(&g,&error));assert(lie_flow_destroy(&flow)==LIE_FLOW_OK);
        ok(lie_cuda_qwen_execution_rebind(owner,&x,&window,&admission,&error));
        ok(x.snapshot(x.context,&empty,&error));assert(empty.phase==LIE_EXECUTION_IDLE && !empty.position && !empty.rows && empty.ticket>=preceding_generation);
        if(trial<2)assert(empty.ticket>preceding_generation);
        preceding_generation=empty.ticket;
        assert(session_test_state_creates==creates+1 && snapshot(p).borrowers==1 && !snapshot(p).consumers);
    }
    ok(lie_cuda_qwen_execution_close(&owner,&error));assert(!snapshot(p).borrowers);close_pipeline(&p,q,wake);
    puts("One retained dynamic slot: repeat request, active/no-credit cancellation, versions0/1/2/3/4 and monotonic tickets PASS (HOST/STUB ONLY)");
}
static void bf16_table_pipeline(lie_io *q,lie_wake *wake) {
    /* Synthetic BF16 rows share one file but remain two gather groups. This
     * checks byte/lifetime routing only; it is not numerical model evidence. */
    qwen_model_fixture fixture;qwen_model_fixture_create_bf16_ple(&fixture);
    lie_weight_index *index=NULL;lie_qwen_model_weights *model=NULL;
    ok(lie_weight_index_open(fixture.directory,&index,&error));
    ok(lie_qwen_model_weights_bind(index,&fixture.config,&model,&error));ok(lie_qwen_model_weights_verify(model,&error));
    const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(model,0);assert(lie_qwen_ple_weights_table_bits(w)==16);
    const uint64_t ids[]={7,6,8,7,35,0,1,1};lie_affine4_layout raw;size_t scratch;
    ok(lie_qwen_ple_weights_gather_layout(w,8,&raw,&scratch,&error));
    assert(raw.words_bytes==512 && raw.scales_offset==512 && raw.biases_offset==512 && raw.bytes==512);
    lie_qwen_ple_host_sizes host;ok(lie_qwen_ple_host_plan_native(w,8,2,&host,&error));assert(host.groups==2 && host.mapped_virtual_bytes);
    assert(lie_qwen_ple_ssd_plan(w,8,&host,&error)==LIE_INVALID);
    assert(lie_qwen_ple_weights_gather(w,ids,8,NULL,0,NULL,0,NULL,&error)==LIE_UNSUPPORTED);
    for(unsigned requested_ssd=0;requested_ssd<2;++requested_ssd) {
        lie_qwen_ple_storage selected=requested_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED;
        lie_qwen_ple_pipeline *p=NULL;lie_qwen_ple_pipeline_options o={7,4,2,UINT64_MAX};lie_qwen_ple_startup_sizes cold;
        ok(lie_qwen_ple_pipeline_startup_plan_storage(model,selected,&cold,&error));
        assert(cold.tables==1 && (requested_ssd?!cold.total_bytes:cold.source_bytes==36*64));
        ok(lie_qwen_ple_pipeline_create_storage(model,q,wake,&o,selected,1,&p,&error));
        assert(lie_qwen_ple_pipeline_storage(p)==LIE_QWEN_PLE_MAPPED && lie_qwen_ple_pipeline_table_storage(p,0)==LIE_QWEN_PLE_MAPPED);
        ok(lie_qwen_ple_pipeline_startup_enable(p,cold.total_bytes,&error));ok(lie_qwen_ple_pipeline_startup_bind_deferred(p,model,&error));
        uint64_t mapped=1;ok(lie_qwen_ple_pipeline_mapping_snapshot(p,&mapped,&error));assert(!mapped);
        ok(lie_qwen_ple_pipeline_startup_map(p,0,&error));ok(lie_qwen_ple_pipeline_mapping_snapshot(p,&mapped,&error));assert(mapped);
        ok(lie_qwen_ple_pipeline_startup_start(p,0,&error));ok(lie_qwen_ple_pipeline_startup_seal(p,1,&error));
        uint32_t ready=0;
        for(unsigned step=0;step<64 && !ready;++step) {
            drain(q,wake);ok(lie_qwen_ple_pipeline_startup_poll(p,&ready,&error));
            if(!ready)readable(lie_wake_fd(wake,LIE_WAKE_NOTICE));
        }
        assert(ready);ok(lie_qwen_ple_pipeline_startup_ready(p,&error));ok(lie_qwen_ple_pipeline_startup_lock(p,0,0,&error));
        lie_qwen_ple_pipeline_state before=snapshot(p);uint32_t accepted=0;
        ok(lie_qwen_ple_pipeline_prefetch(p,0,ids,8,&accepted,&error));assert(accepted && snapshot(p).submitted==before.submitted);
        lie_qwen_ple_pipeline_ticket ticket;ok(lie_qwen_ple_pipeline_gather(p,0,ids,8,&ticket,&accepted,&error));assert(accepted);
        lie_qwen_ple_pipeline_result rows=result(p,ticket,q,wake);assert(rows.status==LIE_OK && rows.bytes==512 && rows.stats.read_calls==2 && rows.stats.source_bytes==512);
        const unsigned char *data=rows.data;
        for(unsigned row=0;row<8;++row)for(unsigned col=0;col<32;++col) {
            unsigned shard=ids[row]>=7,local=(unsigned)ids[row]-(shard?7:0);
            uint16_t expected=(uint16_t)(0x3e00+shard*2048+local*32+col);size_t at=((size_t)row*32+col)*2;
            assert(data[at]==(unsigned char)expected && data[at+1]==(unsigned char)(expected>>8));
        }
        assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && p);
        ok(lie_qwen_ple_pipeline_release(p,ticket,&error));close_pipeline(&p,q,wake);
    }
    lie_qwen_model_weights_close(&model);lie_weight_index_close(&index);qwen_model_fixture_close(&fixture);
}
int main(void) {
    creator=pthread_self();qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *index=NULL;lie_qwen_model_weights *h=NULL;
    ok(lie_weight_index_open(f.directory,&index,&error));ok(lie_qwen_model_weights_bind(index,&f.config,&h,&error));ok(lie_qwen_model_weights_verify(h,&error));
    lie_wake *wake=NULL;lie_wake_options wo={10,lie_wake_storage()};ok(lie_wake_create(&wo,&wake,&error));lie_io *q=queue(wake);raw_tables(h,q,wake);storage_routes(h,q,wake);bf16_table_pipeline(q,wake);
    lie_cuda_qwen_weights *weights=NULL;lie_cuda_qwen_weight_options budget={128*1024*1024,32*1024*1024};ok(lie_cuda_qwen_weights_create(h,&budget,&weights,&error));for(uint32_t i=0;i<1+f.config.layers+f.config.ple_count;++i)ok(lie_cuda_qwen_weights_load(weights,i,&error));
    for(uint32_t mode=0;mode<3;++mode)generation(h,weights,q,wake,mode,0);
    for(uint32_t mode=0;mode<3;++mode)generation(h,weights,q,wake,mode,1);
    dynamic_room(h,weights,q,wake);
    reusable_generation(h,weights,q,wake);
    assert(lie_io_stop(q)==LIE_IO_OK);
    for(;;) { drain(q,wake);lie_io_state s;assert(lie_io_snapshot(q,&s)==LIE_IO_OK);if(s.worker_done)break;readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
    assert(lie_io_close(&q)==LIE_IO_OK);ok(lie_wake_close(&wake,&error));ok(lie_cuda_qwen_weights_close(&weights,&error));lie_qwen_model_weights_close(&h);lie_weight_index_close(&index);qwen_model_fixture_close(&f);
    extern unsigned session_test_resources;assert(!session_test_resources);
    puts("Model-wide PLE pipeline: complete sparse bytes, shared reuse, independent next-read/current progress, history, cancellation and failed-read retirement PASS (HOST/STUB ONLY)");return 0;
}
