/* SPDX-License-Identifier: MIT */
/* Shared session orchestration; CPU build uses explicit boundary stubs only. */
#include "lie/cuda_qwen_session.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static lie_error error;static atomic_int read_failure;static unsigned windows;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if(atomic_exchange(&read_failure,0)) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
#define CUDA(x) do { cudaError_t ce=(x);if(ce!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(ce));assert(ce==cudaSuccess); } while(0)
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"LIE: %s (%u)\n",error.message,(unsigned)r);assert(r==LIE_OK); }
static const lie_cuda_qwen_session_options options={64,33,8,10,256u*1024u*1024u,1024u*1024u,4u*1024u*1024u};
static lie_cuda_qwen_session_status state(lie_cuda_qwen_session *s) { lie_cuda_qwen_session_status st;ok(lie_cuda_qwen_session_snapshot(s,&st,&error));return st; }
static lie_cuda_qwen_session *create(lie_cuda_qwen_weights *w,lie_io *q) { lie_cuda_qwen_session *s=NULL;ok(lie_cuda_qwen_session_create(w,q,&options,&s,&error));return s; }
static void wait_io(lie_io *q) { struct pollfd f={lie_io_fd(q),POLLIN,0};int n;do { n=poll(&f,1,10000); } while(n<0 && errno==EINTR);assert(n==1 && (f.revents&POLLIN)); }
static void pump(lie_cuda_qwen_session **s,lie_cuda_qwen_session_ticket *t,unsigned count,lie_io *q) {
    for(;;) {
        assert(lie_io_drain(q)==LIE_IO_OK);unsigned ready=0,runnable=0;
        struct pollfd f[5]={{lie_io_fd(q),POLLIN,0}};assert(count<=2);
        for(unsigned i=0;i<count;++i) {
            if(state(s[i]).phase!=LIE_QWEN_SESSION_READY)ok(lie_cuda_qwen_session_advance(s[i],t[i],&error));
            lie_cuda_qwen_session_status st=state(s[i]);ready+=st.phase==LIE_QWEN_SESSION_READY;runnable+=st.phase==LIE_QWEN_SESSION_RUNNABLE;
            f[1+2*i]=(struct pollfd){st.phase==LIE_QWEN_SESSION_WAIT_GPU?lie_cuda_qwen_session_fd(s[i],0):-1,POLLIN,0};
            f[2+2*i]=(struct pollfd){st.phase==LIE_QWEN_SESSION_WAIT_GPU?lie_cuda_qwen_session_fd(s[i],1):-1,POLLIN,0};
        }
        if(ready==count)return;
        if(runnable)continue;
        int n;do { n=poll(f,1+2*count,10000); } while(n<0 && errno==EINTR);assert(n>0);
    }
}
static void tokens(int32_t *ids,unsigned rows) { for(unsigned i=0;i<rows;++i)ids[i]=i==3?99:(int32_t)(i%7+1); }
static uint64_t logits(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,uint16_t *out) {
    const uint16_t *p;uint32_t n;ok(lie_cuda_qwen_session_logits(s,t,&p,&n,&error));assert(n==129);uint64_t hash=UINT64_C(14695981039346656037);unsigned nonzero=0;
    for(unsigned i=0;i<n;++i) { uint32_t bits=(uint32_t)p[i]<<16;float f;memcpy(&f,&bits,4);assert(isfinite(f));nonzero|=f!=0; }
    assert(nonzero);memcpy(out,p,n*2);for(unsigned i=0;i<n*2;++i)hash=(hash^((const unsigned char*)p)[i])*UINT64_C(1099511628211);return hash;
}
static void run(lie_cuda_qwen_session *s,lie_io *q,unsigned rows,unsigned mode,unsigned cancel,unsigned accept,uint16_t *out) {
    int32_t ids[33];tokens(ids,rows);lie_cuda_qwen_session_ticket t;unsigned before=state(s).position;
    ok(lie_cuda_qwen_session_begin(s,ids,rows,mode,&t,&error));ids[0]=9;
    assert(lie_cuda_qwen_session_close(&s,&error)==LIE_INVALID && lie_cuda_qwen_session_resolve(s,t,1,&error)==LIE_INVALID);
    if(cancel==1)ok(lie_cuda_qwen_session_cancel(s,t,&error));
    if(cancel==2) {
        while(state(s).phase!=LIE_QWEN_SESSION_WAIT_GPU) {
            assert(lie_io_drain(q)==LIE_IO_OK);ok(lie_cuda_qwen_session_advance(s,t,&error));
            if(state(s).phase==LIE_QWEN_SESSION_WAIT_IO)wait_io(q);
        }
        lie_io_state st;assert(lie_io_snapshot(q,&st)==LIE_IO_OK && st.borrowed==1);ok(lie_cuda_qwen_session_cancel(s,t,&error));
    }
    pump(&s,&t,1,q);uint64_t hash=0;
    if(cancel) { const uint16_t *p;uint32_t n;assert(lie_cuda_qwen_session_logits(s,t,&p,&n,&error)==LIE_CANCELLED);assert(lie_cuda_qwen_session_resolve(s,t,1,&error)==LIE_CANCELLED); }
    else if(mode==LIE_QWEN_SESSION_PREFILL_STATE) { const uint16_t *p=(const uint16_t*)1;uint32_t n=99;assert(lie_cuda_qwen_session_logits(s,t,&p,&n,&error)==LIE_INVALID && p==(const uint16_t*)1 && n==99); }
    else hash=logits(s,t,out);
    assert(state(s).position==before && !state(s).pending_io && !state(s).borrowed_io);
    ok(lie_cuda_qwen_session_resolve(s,t,accept,&error));assert(state(s).position==before+(accept?rows:0));++windows;
    printf("{\"scope\":\"session-%s\",\"rows\":%u,\"prefill\":%u,\"cancel\":%u,\"accepted\":%u,\"position\":%u,\"logits_hash\":\"%016llx\"}\n",
#ifdef LIE_SESSION_STUB
        "CPU-STUB-NOT-INFERENCE",
#else
        "synthetic-GPU",
#endif
        rows,mode,cancel,accept,state(s).position,(unsigned long long)hash);
}
#ifndef LIE_SESSION_STUB
/* Independent direct graph/state control, retaining the reference's prefix.
 * It deliberately drains for comparison; production session pump never does. */
typedef struct { lie_cuda_qwen_state *state;lie_cuda_qwen_graph *graph; } direct;
static direct direct_create(lie_cuda_qwen_weights *w,const lie_qwen_mlx_config *c) {
    direct d={0};lie_cuda_qwen_state_options so={64,33,8,0,128u*1024u*1024u,4096};lie_cuda_qwen_graph_options go={33,64,8,0,128u*1024u*1024u};
    ok(lie_cuda_qwen_state_create(c,&so,&d.state,&error));ok(lie_cuda_qwen_graph_create(w,&go,&d.graph,&error));return d;
}
static void direct_run(direct *d,const lie_qwen_ple_weights *w,lie_io *q,unsigned rows,unsigned mode,unsigned accept,uint16_t *out) {
    int32_t ids[33];tokens(ids,rows);lie_cuda_qwen_state_ticket t;ok(lie_cuda_qwen_state_begin(d->state,ids,rows,&t,&error));lie_cuda_qwen_state_view v;ok(lie_cuda_qwen_state_borrow(d->state,&v,&error));
    lie_qwen_ngram_info ni;ok(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&ni,&error));unsigned count=rows*ni.heads;uint64_t *indices=malloc((size_t)count*8);assert(indices);
    ok(lie_qwen_ngram_ids(lie_qwen_ple_weights_ngram(w),v.history,v.tokens,rows,indices,count,&error));lie_affine4_layout l;size_t scratch_bytes;ok(lie_qwen_ple_weights_gather_layout(w,count,&l,&scratch_bytes,&error));
    void *host=NULL,*scratch=malloc(scratch_bytes);assert(scratch);CUDA(cudaMallocHost(&host,l.bytes));lie_qwen_ple_read request={w,indices,count,host,scratch,l.bytes,scratch_bytes,{0}};lie_io_ticket it;
    assert(lie_io_submit(q,lie_qwen_ple_read_run,&request,sizeof(request),&it)==LIE_IO_OK);ok(lie_cuda_qwen_state_hold(d->state,&error));ok(lie_cuda_qwen_graph_begin(d->graph,d->state,t,mode,0,&error));
    lie_io_result result={0};unsigned borrowed=0;
    for(;;) {
        lie_cuda_qwen_graph_next next;ok(lie_cuda_qwen_graph_step(d->graph,NULL,0,&next,&error));
        if(next.progress==LIE_QWEN_GRAPH_PLE) {
            for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_io_status r=lie_io_take_ticket(q,it,&result);if(r==LIE_IO_OK)break;assert(r==LIE_IO_WOULD_BLOCK);wait_io(q); }
            assert(result.status==LIE_OK && !result.cancelled);borrowed=1;ok(lie_cuda_qwen_graph_step(d->graph,host,l.bytes,&next,&error));
        }
        if(next.progress==LIE_QWEN_GRAPH_SEALED)break;
    }
    CUDA(cudaStreamSynchronize(v.stream));uint32_t done;ok(lie_cuda_qwen_state_poll(d->state,t,&done,&error));assert(done && borrowed);
    lie_cuda_span p;uint32_t nr;ok(lie_cuda_qwen_graph_logits(d->graph,&p,&nr,&error));assert(nr==rows);
    CUDA(cudaMemcpyAsync(out,(const char*)p.data+(rows-1)*129*2,129*2,cudaMemcpyDeviceToHost,v.stream));CUDA(cudaStreamSynchronize(v.stream));
    assert(lie_io_release(q,it)==LIE_IO_OK);ok(lie_cuda_qwen_state_release(d->state,&error));ok(lie_cuda_qwen_graph_retire(d->graph,&error));ok(lie_cuda_qwen_state_resolve(d->state,t,accept,&error));CUDA(cudaFreeHost(host));free(scratch);free(indices);
}
#endif
static void matrix(lie_cuda_qwen_weights *w,lie_io *q,const lie_qwen_model_weights *host,uint16_t references[2][3][129]) {
#ifdef LIE_SESSION_STUB
    (void)host;
#endif
    const unsigned sizes[]={1,7,33};
    for(unsigned mode=0;mode<2;++mode)for(unsigned k=0;k<3;++k) {
        lie_cuda_qwen_session *s=create(w,q);uint16_t a[129],b[129];unsigned rows=sizes[k];
        run(s,q,rows,mode,0,0,a);memcpy(references[mode][k],a,sizeof(a));run(s,q,rows,mode,0,0,b);assert(!memcmp(a,b,sizeof(a)));
        run(s,q,rows,mode,1,0,b);run(s,q,rows,mode,2,0,b);run(s,q,rows,mode,0,1,b);assert(!memcmp(a,b,sizeof(a)));
#ifndef LIE_SESSION_STUB
        direct d=direct_create(w,lie_qwen_model_weights_config(host));direct_run(&d,lie_qwen_model_weights_ple(host,0),q,rows,mode,1,b);assert(!memcmp(a,b,sizeof(a)));
#endif
        run(s,q,1,0,0,0,a);run(s,q,1,0,0,1,b);assert(!memcmp(a,b,sizeof(a)));
#ifndef LIE_SESSION_STUB
        direct_run(&d,lie_qwen_model_weights_ple(host,0),q,1,0,1,b);assert(!memcmp(a,b,sizeof(a)));ok(lie_cuda_qwen_graph_close(&d.graph,&error));ok(lie_cuda_qwen_state_close(&d.state,&error));
#endif
        ok(lie_cuda_qwen_session_close(&s,&error));
    }
}
static void interleave(lie_cuda_qwen_weights *w,lie_io *q,uint16_t references[2][3][129]) {
    lie_cuda_qwen_session *s[2]={create(w,q),create(w,q)},*third=create(w,q);lie_cuda_qwen_session_ticket t[2],refused={0};int32_t ids[7];tokens(ids,7);
    for(unsigned cancel=0;cancel<2;++cancel) {
        ok(lie_cuda_qwen_session_begin(s[0],ids,7,1,&t[0],&error));ok(lie_cuda_qwen_session_begin(s[1],ids,1,0,&t[1],&error));
        assert(lie_cuda_qwen_session_begin(third,ids,1,0,&refused,&error)==LIE_RESOURCE_LIMIT && !refused.owner && state(third).phase==LIE_QWEN_SESSION_IDLE);
        if(cancel)ok(lie_cuda_qwen_session_cancel(s[0],t[0],&error));
        /* Reverse inspection exercises ticket-specific result ownership. */
        lie_cuda_qwen_session *reverse[]={s[1],s[0]};lie_cuda_qwen_session_ticket rt[]={t[1],t[0]};pump(reverse,rt,2,q);
        uint16_t out[129];logits(s[1],t[1],out);assert(!memcmp(out,references[0][0],sizeof(out)));
        if(!cancel) { logits(s[0],t[0],out);assert(!memcmp(out,references[1][1],sizeof(out))); }
        else assert(state(s[0]).outcome==LIE_CANCELLED);
        for(unsigned i=0;i<2;++i)ok(lie_cuda_qwen_session_resolve(s[i],t[i],0,&error));
        windows+=2;
    }
    for(unsigned i=0;i<2;++i)ok(lie_cuda_qwen_session_close(&s[i],&error));
    ok(lie_cuda_qwen_session_close(&third,&error));
    puts("Two sessions, one I/O worker, reverse completion consumption, admission pressure and independent cancellation: PASS");
}
static void state_only(lie_cuda_qwen_weights *w,lie_io *q) {
    lie_cuda_qwen_session *s[2]={create(w,q),create(w,q)};uint16_t a[129],b[129];
    int32_t ids[7];tokens(ids,7);lie_cuda_qwen_session_ticket invalid={0};
    assert(lie_cuda_qwen_session_begin(s[1],ids,7,3,&invalid,&error)==LIE_INVALID && !invalid.owner && state(s[1]).phase==LIE_QWEN_SESSION_IDLE);
    run(s[0],q,7,LIE_QWEN_SESSION_PREFILL,0,1,a);
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_heads,session_test_copies,session_test_arms;
    unsigned heads=session_test_heads,copies=session_test_copies,arms=session_test_arms;
#endif
    run(s[1],q,7,LIE_QWEN_SESSION_PREFILL_STATE,0,0,b);
#ifdef LIE_SESSION_STUB
    assert(session_test_heads==heads && session_test_copies==copies && session_test_arms==arms+1);
#endif
    run(s[1],q,7,LIE_QWEN_SESSION_PREFILL_STATE,1,0,b);
    run(s[1],q,7,LIE_QWEN_SESSION_PREFILL_STATE,2,0,b);
    run(s[1],q,7,LIE_QWEN_SESSION_PREFILL_STATE,0,1,b);
    run(s[0],q,1,LIE_QWEN_SESSION_DECODE,0,1,a);
    run(s[1],q,1,LIE_QWEN_SESSION_DECODE,0,1,b);
    assert(!memcmp(a,b,sizeof(a)) && state(s[0]).position==8 && state(s[1]).position==8);
    for(unsigned i=0;i<2;++i)ok(lie_cuda_qwen_session_close(&s[i],&error));
    puts("State-only prefill: no logits loan, discard/cancel recovery and exact next-decode logits match: PASS");
}
static void io_failure(lie_cuda_qwen_weights *w,lie_io *q) {
    lie_cuda_qwen_session *s=create(w,q);int32_t id=1;lie_cuda_qwen_session_ticket t;atomic_store(&read_failure,1);ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));pump(&s,&t,1,q);
    assert(state(s).outcome==LIE_BACKEND_FAILED && !state(s).position && !atomic_load(&read_failure));
    assert(lie_cuda_qwen_session_resolve(s,t,1,&error)==LIE_BACKEND_FAILED);ok(lie_cuda_qwen_session_resolve(s,t,0,&error));assert(state(s).phase==LIE_QWEN_SESSION_FAILED);
    ok(lie_cuda_qwen_session_close(&s,&error));++windows;puts("Injected sparse-read error: candidate discarded, session poisoned, shared resources retained: PASS");
}
static void *other(void *p) { lie_cuda_qwen_session *s=p;lie_cuda_qwen_session_status st;assert(lie_cuda_qwen_session_snapshot(s,&st,NULL)==LIE_WRONG_OWNER && lie_cuda_qwen_session_close(&s,NULL)==LIE_WRONG_OWNER);return NULL; }
#ifdef LIE_SESSION_STUB
extern unsigned session_test_fault,session_test_skip,session_test_resources,session_test_arms;extern int session_test_device;
static void original_acceptance(lie_cuda_qwen_weights *w,lie_io *q,const lie_qwen_model_weights *host) {
    lie_cuda_qwen_session_sizes z;ok(lie_cuda_qwen_session_cycle_plan(host,&options,&z,&error));
    lie_cuda_qwen_session_options o=options;o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;o.host_budget_bytes=z.host_bytes;
    for(unsigned i=0;i<3;++i){lie_cuda_qwen_session_options small=o;if(!i)--small.device_budget_bytes;else if(i==1)--small.pinned_budget_bytes;else --small.host_budget_bytes;lie_cuda_qwen_session *s=NULL;assert(lie_cuda_qwen_session_cycle_create(w,q,&small,&s,&error)==LIE_RESOURCE_LIMIT && !s);}
    for(unsigned cancelled=0;cancelled<2;++cancelled) {
        lie_cuda_qwen_session *s=NULL;ok(lie_cuda_qwen_session_cycle_create(w,q,&o,&s,&error));int32_t id=1;lie_cuda_qwen_session_ticket t;
        ok(lie_cuda_qwen_session_begin(s,&id,1,LIE_QWEN_SESSION_PREFILL,&t,&error));pump(&s,&t,1,q);ok(lie_cuda_qwen_session_resolve(s,t,1,&error));assert(state(s).position==1 && state(s).phase==LIE_QWEN_SESSION_IDLE);
        ok(lie_cuda_qwen_session_begin(s,&id,1,LIE_QWEN_SESSION_DECODE,&t,&error));pump(&s,&t,1,q);ok(lie_cuda_qwen_session_resolve(s,t,1,&error));
        assert(state(s).phase==LIE_QWEN_SESSION_WAIT_GPU && state(s).position==1 && state(s).rows==1);
        assert(lie_cuda_qwen_session_resolve(s,t,0,&error)==LIE_INVALID && lie_cuda_qwen_session_close(&s,&error)==LIE_INVALID);
        if(cancelled)ok(lie_cuda_qwen_session_cancel(s,t,&error));
        for(unsigned n=0;n<16 && state(s).phase!=LIE_QWEN_SESSION_IDLE;++n)ok(lie_cuda_qwen_session_advance(s,t,&error));
        assert(state(s).phase==LIE_QWEN_SESSION_IDLE && state(s).position==2 && !state(s).rows && state(s).outcome==(cancelled?LIE_CANCELLED:LIE_OK));
        ok(lie_cuda_qwen_session_close(&s,&error));
    }
}
static void close_failed(lie_cuda_qwen_session **s,lie_io *q) {
    session_test_fault=0;session_test_skip=0;
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_status r=lie_cuda_qwen_session_close(s,&error);if(r==LIE_OK)return;assert(r==LIE_INVALID && *s);wait_io(q); }
}
static void faults(lie_cuda_qwen_weights *w,lie_io *q) {
    unsigned baseline=session_test_resources,cases=0;lie_cuda_qwen_session *s=NULL;int32_t id=1;
    for(unsigned kind=1;kind<=8;++kind) { session_test_fault=kind;assert(lie_cuda_qwen_session_create(w,q,&options,&s,&error)!=LIE_OK && !session_test_fault);close_failed(&s,q);assert(session_test_resources==baseline);++cases; }
    const unsigned kinds[]={9,10,11,6,12,13,14,15,16,17};
    for(unsigned i=0;i<sizeof(kinds)/sizeof(*kinds);++i) {
        s=create(w,q);session_test_fault=kinds[i];lie_cuda_qwen_session_ticket t;lie_status r=lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error);
        while(r==LIE_OK) {
            assert(lie_io_drain(q)==LIE_IO_OK);r=lie_cuda_qwen_session_advance(s,t,&error);if(r!=LIE_OK)break;
            if(state(s).phase==LIE_QWEN_SESSION_WAIT_IO)wait_io(q);
        }
        assert(r==LIE_BACKEND_FAILED && !session_test_fault);close_failed(&s,q);assert(session_test_resources==baseline);++cases;
    }
    for(unsigned kind=18;kind<=19;++kind) {
        s=create(w,q);lie_cuda_qwen_session_ticket t;ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));pump(&s,&t,1,q);session_test_fault=kind;
        assert(lie_cuda_qwen_session_resolve(s,t,1,&error)==LIE_BACKEND_FAILED && !session_test_fault);close_failed(&s,q);assert(session_test_resources==baseline);++cases;
    }
    for(unsigned kind=20;kind<=25;++kind) {
        s=create(w,q);session_test_fault=kind;assert(lie_cuda_qwen_session_close(&s,&error)==LIE_BACKEND_FAILED && s && !session_test_fault);
        close_failed(&s,q);assert(session_test_resources==baseline);++cases;
    }
    s=create(w,q);session_test_device=1;assert(lie_cuda_qwen_session_close(&s,&error)==LIE_WRONG_OWNER);session_test_device=0;close_failed(&s,q);
    printf("Session ownership: %u injected runtime boundaries retired without leaks: PASS (CPU STUB ONLY)\n",cases);
}
static void sampling_faults(lie_cuda_qwen_weights *w,lie_io *q) {
    unsigned baseline=session_test_resources;lie_cuda_qwen_session *s=NULL;
    session_test_fault=8;session_test_skip=1;
    assert(lie_cuda_qwen_session_create(w,q,&options,&s,&error)==LIE_BACKEND_FAILED && !session_test_fault);
    close_failed(&s,q);assert(session_test_resources==baseline);
    s=create(w,q);session_test_fault=24;session_test_skip=1;
    assert(lie_cuda_qwen_session_close(&s,&error)==LIE_BACKEND_FAILED && s && !session_test_fault);
    close_failed(&s,q);assert(session_test_resources==baseline);
    const lie_sampling sampling={1234,0,.95,20};int32_t id=1;uint32_t selected;
    for(unsigned i=0;i<2;++i) {
        s=create(w,q);ok(lie_cuda_qwen_session_sampling(s,&sampling,&selected,&error));assert(selected);
        lie_cuda_qwen_session_ticket t;ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));
        session_test_fault=i?16:26;lie_status r=LIE_OK;
        while(r==LIE_OK) { assert(lie_io_drain(q)==LIE_IO_OK);r=lie_cuda_qwen_session_advance(s,t,&error);if(r==LIE_OK && state(s).phase==LIE_QWEN_SESSION_WAIT_IO)wait_io(q); }
        assert(r==LIE_BACKEND_FAILED && !session_test_fault);close_failed(&s,q);assert(session_test_resources==baseline);
    }
    s=create(w,q);ok(lie_cuda_qwen_session_sampling(s,&sampling,&selected,&error));
    lie_cuda_qwen_session_ticket t;ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));session_test_fault=27;pump(&s,&t,1,q);
    const int32_t *token=(const int32_t*)1;
    assert(state(s).outcome==LIE_BACKEND_FAILED && lie_cuda_qwen_session_token(s,t,&token,&error)==LIE_BACKEND_FAILED && token==(const int32_t*)1);
    assert(lie_cuda_qwen_session_resolve(s,t,1,&error)==LIE_BACKEND_FAILED);ok(lie_cuda_qwen_session_resolve(s,t,0,&error));assert(state(s).phase==LIE_QWEN_SESSION_IDLE && !state(s).position);
    ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));pump(&s,&t,1,q);ok(lie_cuda_qwen_session_token(s,t,&token,&error));assert(*token==0);ok(lie_cuda_qwen_session_resolve(s,t,0,&error));
    unsigned arms=session_test_arms;ok(lie_cuda_qwen_session_begin(s,&id,1,0,&t,&error));
    while(session_test_arms<arms+2) { assert(lie_io_drain(q)==LIE_IO_OK);ok(lie_cuda_qwen_session_advance(s,t,&error));if(state(s).phase==LIE_QWEN_SESSION_WAIT_IO)wait_io(q); }
    ok(lie_cuda_qwen_session_cancel(s,t,&error));pump(&s,&t,1,q);token=(const int32_t*)1;
    assert(lie_cuda_qwen_session_token(s,t,&token,&error)==LIE_CANCELLED && token==(const int32_t*)1);ok(lie_cuda_qwen_session_resolve(s,t,0,&error));assert(!state(s).position);
    close_failed(&s,q);assert(session_test_resources==baseline);
    puts("Device sampling allocation/enqueue/readback/late-cancel and numerical discard/recovery boundaries PASS (CPU STUB ONLY)");
}
#endif
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *index=NULL;lie_qwen_model_weights *host=NULL;lie_cuda_qwen_weights *weights=NULL;
    ok(lie_weight_index_open(f.directory,&index,&error));ok(lie_qwen_model_weights_bind(index,&f.config,&host,&error));ok(lie_qwen_model_weights_verify(host,&error));
    const lie_cuda_qwen_weight_options budget={128u*1024u*1024u,32u*1024u*1024u};ok(lie_cuda_qwen_weights_create(host,&budget,&weights,&error));for(unsigned i=0;i<4;++i)ok(lie_cuda_qwen_weights_load(weights,i,&error));
    lie_io *q=NULL;lie_io_options io={2,sizeof(lie_qwen_ple_read),65536,4};assert(lie_io_create(&io,&q)==LIE_IO_OK);
    lie_cuda_qwen_session_sizes plan;ok(lie_cuda_qwen_session_plan(host,&options,&plan,&error));
    lie_cuda_qwen_state_options so={options.capacity,options.max_rows,options.kv_bits,0,0,0};lie_cuda_qwen_state_sizes sz;ok(lie_cuda_qwen_state_plan(&f.config,&so,&sz,&error));
    lie_cuda_qwen_graph_options go={options.max_rows,options.capacity,options.kv_bits,1,0};lie_cuda_qwen_graph_sizes gz;ok(lie_cuda_qwen_graph_plan(host,&go,&gz,&error));
    lie_cuda_sampling_sizes sampling;ok(lie_cuda_sampling_plan(f.config.vocab,&sampling,&error));
    assert(plan.device_bytes==sz.device_bytes+gz.device_bytes+((sampling.scratch_bytes+7)&~UINT64_C(7))+sampling.output_bytes && gz.logits_bytes==(uint64_t)f.config.vocab*2);
    for(unsigned i=0;i<3;++i) { lie_cuda_qwen_session_options o=options;lie_cuda_qwen_session *s=NULL;if(i==0)o.device_budget_bytes=plan.device_bytes-1;else if(i==1)o.pinned_budget_bytes=plan.pinned_bytes-1;else o.host_budget_bytes=plan.host_bytes-1;assert(lie_cuda_qwen_session_create(weights,q,&o,&s,&error)==LIE_RESOURCE_LIMIT && !s); }
    lie_cuda_qwen_session *s=create(weights,q);pthread_t peer;assert(!pthread_create(&peer,NULL,other,s) && !pthread_join(peer,NULL));ok(lie_cuda_qwen_session_close(&s,&error));
    uint16_t reference[2][3][129];matrix(weights,q,host,reference);interleave(weights,q,reference);state_only(weights,q);io_failure(weights,q);
#ifdef LIE_SESSION_STUB
    original_acceptance(weights,q,host);
    faults(weights,q);
    sampling_faults(weights,q);
#endif
    assert(lie_io_stop(q)==LIE_IO_OK);
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_io_state st;assert(lie_io_snapshot(q,&st)==LIE_IO_OK);if(st.worker_done)break;wait_io(q); }
    assert(lie_io_close(&q)==LIE_IO_OK);ok(lie_cuda_qwen_weights_close(&weights,&error));lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);qwen_model_fixture_close(&f);
#ifdef LIE_SESSION_STUB
    assert(!session_test_resources);printf("Shared Qwen session: %u windows PASS (CPU STUB ONLY, NO NUMERICAL FORWARD)\n",windows);
#else
    printf("Shared Qwen session: %u windows, 12 independent direct-graph comparisons PASS (SYNTHETIC GPU ONLY)\n",windows);
#endif
    return 0;
}
