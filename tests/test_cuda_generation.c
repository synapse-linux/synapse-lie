/* SPDX-License-Identifier: MIT */
/* Shared generic controller against the owned CUDA text path. Synthetic weights. */
#include "lie/cuda_qwen_execution.h"
#include "qwen_model_fixture.h"
#ifndef LIE_SESSION_STUB
#include "lie/cuda_head.h"
#include <cuda_runtime_api.h>
static unsigned session_test_heads,session_test_copies;
lie_status __real_lie_cuda_head_enqueue(const lie_cuda_head_args *,lie_error *);
lie_status __wrap_lie_cuda_head_enqueue(const lie_cuda_head_args *a,lie_error *e) { ++session_test_heads;return __real_lie_cuda_head_enqueue(a,e); }
cudaError_t __real_cudaMemcpyAsync(void *,const void *,size_t,enum cudaMemcpyKind,cudaStream_t);
cudaError_t __wrap_cudaMemcpyAsync(void *d,const void *s,size_t n,enum cudaMemcpyKind k,cudaStream_t stream) { if(k==cudaMemcpyDeviceToHost && n==129*2)++session_test_copies;return __real_cudaMemcpyAsync(d,s,n,k,stream); }
#else
extern unsigned session_test_heads,session_test_copies;
#endif
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
static lie_error error;static unsigned predictions,requests;
static const lie_cuda_qwen_session_options options={64,7,8,10,256u*1024u*1024u,1024u*1024u,4u*1024u*1024u};
static const lie_sampling sampling={1234,1,.95,20};
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"Generation: %u %s\n",(unsigned)r,error.message);assert(r==LIE_OK); }
static void poll_fds(struct pollfd *f,nfds_t n) { int r;do { r=poll(f,n,10000); }while(r<0 && errno==EINTR);assert(r>0); }
static lie_generator_state state(lie_generator *g) { lie_generator_state s;ok(lie_generator_snapshot(g,&s,&error));return s; }
static void tokens(int32_t *p,unsigned n) { for(unsigned i=0;i<n;++i)p[i]=(int32_t)(i%7+1); }
static void reference(lie_cuda_qwen_weights *weights,lie_io *io,const int32_t *prompt,unsigned n,int32_t out[5]) {
    lie_cuda_qwen_session *s=NULL;ok(lie_cuda_qwen_session_create(weights,io,&options,&s,&error));lie_sampler *sampler=NULL;ok(lie_sampler_create(129,&sampling,4096,&sampler,&error));
    unsigned fed=0,generated=0;int32_t pending=-1;
    while(generated<5) {
        unsigned rows=fed<n?n-fed:1;if(rows>7)rows=7;unsigned prefill=fed<n;
        lie_cuda_qwen_session_ticket ticket;ok(lie_cuda_qwen_session_begin(s,prefill?prompt+fed:&pending,rows,prefill,&ticket,&error));
        lie_cuda_qwen_session_status st;
        for(;;) {
            assert(lie_io_drain(io)==LIE_IO_OK);ok(lie_cuda_qwen_session_advance(s,ticket,&error));ok(lie_cuda_qwen_session_snapshot(s,&st,&error));
            if(st.phase==LIE_QWEN_SESSION_READY)break;
            if(st.phase==LIE_QWEN_SESSION_RUNNABLE)continue;
            struct pollfd f[]={{lie_io_fd(io),POLLIN,0},{st.phase==LIE_QWEN_SESSION_WAIT_GPU?lie_cuda_qwen_session_fd(s,0):-1,POLLIN,0},{st.phase==LIE_QWEN_SESSION_WAIT_GPU?lie_cuda_qwen_session_fd(s,1):-1,POLLIN,0}};poll_fds(f,3);
        }
        if(!prefill || fed+rows==n) {
            const uint16_t *p;uint32_t vocab;ok(lie_cuda_qwen_session_logits(s,ticket,&p,&vocab,&error));assert(vocab==129);
            ok(lie_sampler_bf16(sampler,p,vocab,st.position+rows,&pending,&error));out[generated++]=pending;++predictions;
        }
        ok(lie_cuda_qwen_session_resolve(s,ticket,1,&error));if(prefill)fed+=rows;
    }
    lie_sampler_destroy(&sampler);ok(lie_cuda_qwen_session_close(&s,&error));
}
static void run(lie_cuda_qwen_weights *weights,lie_io *io,unsigned n,const int32_t expected[5],unsigned cancel,unsigned keep,unsigned host) {
    unsigned heads_before=session_test_heads,copies_before=session_test_copies;
    lie_execution x[2];lie_cuda_qwen_execution *owned[2]={0};lie_generator *g[2]={0};lie_flow *flow[2]={0};int32_t prompt[15];tokens(prompt,n);
    lie_generator_options go={.sampling=sampling,.max_tokens=5,.keep_prefill_logits=keep,.memory_budget_bytes=8192};unsigned count[2]={0};
    for(unsigned i=0;i<2;++i) {
        ok(lie_cuda_qwen_execution_create(weights,io,&options,&owned[i],&x[i],&error));lie_flow_options fo={1,sizeof(lie_generator_token),4096};assert(lie_flow_create(&fo,&flow[i])==LIE_FLOW_OK);
        if(host)x[i].sampling=NULL;
        ok(lie_generator_create(&x[i],prompt,n,&go,flow[i],&g[i],&error));ok(lie_generator_advance(g[i],&error));assert(state(g[i]).phase==LIE_GENERATOR_WAIT_CREDIT);
        assert(lie_flow_request(flow[i],1)==LIE_FLOW_OK);ok(lie_generator_advance(g[i],&error));
    }
    assert(state(g[0]).active && state(g[1]).phase==LIE_GENERATOR_WAIT_IO && !state(g[1]).active);
    unsigned cancelled=0,terminal[2]={0};
    for(unsigned iteration=0;iteration<10000;++iteration) {
        assert(lie_io_drain(io)==LIE_IO_OK);unsigned runnable=0;
        for(unsigned j=0;j<2;++j) {
            unsigned i=1-j;if(terminal[i])continue;
            if(cancel && !cancelled && !i && state(g[i]).phase==LIE_GENERATOR_WAIT_DEVICE) { assert(lie_flow_cancel(flow[i])==LIE_FLOW_OK);cancelled=1; }
            ok(lie_generator_advance(g[i],&error));runnable|=state(g[i]).phase==LIE_GENERATOR_RUNNABLE;
            assert(lie_flow_drain(flow[i],LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);
            for(;;) {
                lie_flow_event e;lie_flow_status r=lie_flow_next(flow[i],&e);if(r==LIE_FLOW_WOULD_BLOCK)break;assert(r==LIE_FLOW_OK);
                if(e.end!=LIE_FLOW_ACTIVE) { assert(e.end==(cancel && !i?LIE_FLOW_CANCELLED:LIE_FLOW_COMPLETE));terminal[i]=1;break; }
                assert(e.bytes==sizeof(lie_generator_token) && e.tokens==1 && e.token_offset==count[i]);lie_generator_token t;memcpy(&t,e.data,sizeof(t));assert(count[i]<5 && t.token==expected[count[i]] && t.position==n+count[i] && t.ordinal==count[i]);
                /* Held consumer storage prevents another step despite credit. */
                assert(lie_flow_request(flow[i],1)==(count[i]==4?LIE_FLOW_CLOSED:LIE_FLOW_OK));lie_generator_state before=state(g[i]);ok(lie_generator_advance(g[i],&error));assert(!state(g[i]).active && state(g[i]).position==before.position);
                assert(lie_flow_release(flow[i],e.ticket)==LIE_FLOW_OK);++count[i];
            }
        }
        if(terminal[0] && terminal[1])break;
        if(runnable)continue;
        struct pollfd f[8];unsigned nfds=0;
        for(unsigned i=0;i<2;++i)if(!terminal[i])for(unsigned kind=0;kind<4;++kind) { int fd=lie_generator_fd(g[i],kind);if(fd>=0)f[nfds++]=(struct pollfd){fd,POLLIN,0}; }
        assert(nfds);poll_fds(f,nfds);
    }
    for(unsigned i=0;i<2;++i) {
        assert(terminal[i] && state(g[i]).phase==LIE_GENERATOR_DONE);lie_generator_state s=state(g[i]);
        if(cancel && !i)assert(cancelled && !count[i] && !s.position && s.finish==LIE_GENERATOR_CANCEL);
        else assert(count[i]==5 && s.output_tokens==5 && s.position==n+4 && s.prefilled==n && s.decode_windows==4 && s.pending_token==expected[4]);
        ok(lie_generator_close(&g[i],&error));assert(lie_flow_destroy(&flow[i])==LIE_FLOW_OK);ok(lie_cuda_qwen_execution_close(&owned[i],&error));++requests;
    }
    unsigned heads=session_test_heads-heads_before,copies=session_test_copies-copies_before;
    if(!cancel)assert(heads==2*(5+(keep?(n+6)/7-1:0)) && copies==(host?heads:0));
    printf("{\"prefill_heads\":%u,\"head_calls\":%u,\"logits_copies\":%u,\"prompt\":%u,\"concurrency\":2,\"cancel_first\":%u,\"output0\":%u,\"output1\":%u,\"reference_equal\":true}\n",keep,heads,copies,n,cancel,count[0],count[1]);
}
int main(void) {
    qwen_model_fixture fixture;qwen_model_fixture_create(&fixture);lie_weight_index *index=NULL;lie_qwen_model_weights *host=NULL;lie_cuda_qwen_weights *weights=NULL;
    ok(lie_weight_index_open(fixture.directory,&index,&error));ok(lie_qwen_model_weights_bind(index,&fixture.config,&host,&error));ok(lie_qwen_model_weights_verify(host,&error));
    lie_cuda_qwen_weight_options budget={128u*1024u*1024u,32u*1024u*1024u};ok(lie_cuda_qwen_weights_create(host,&budget,&weights,&error));for(unsigned i=0;i<4;++i)ok(lie_cuda_qwen_weights_load(weights,i,&error));
    lie_io *io=NULL;lie_io_options io_options={1,sizeof(lie_qwen_ple_read),65536,4};assert(lie_io_create(&io_options,&io)==LIE_IO_OK);
    const unsigned lengths[]={1,7,15};for(unsigned i=0;i<3;++i) { int32_t prompt[15],expected[5];tokens(prompt,lengths[i]);reference(weights,io,prompt,lengths[i],expected);for(unsigned host=0;host<2;++host) { run(weights,io,lengths[i],expected,0,0,host);run(weights,io,lengths[i],expected,0,1,host);run(weights,io,lengths[i],expected,1,0,host); } }
    assert(lie_io_stop(io)==LIE_IO_OK);for(;;) { assert(lie_io_drain(io)==LIE_IO_OK);lie_io_state s;assert(lie_io_snapshot(io,&s)==LIE_IO_OK);if(s.worker_done)break;struct pollfd f={lie_io_fd(io),POLLIN,0};poll_fds(&f,1); }
    assert(lie_io_close(&io)==LIE_IO_OK);ok(lie_cuda_qwen_weights_close(&weights,&error));lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);qwen_model_fixture_close(&fixture);
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_resources;assert(!session_test_resources);printf("Generic CUDA generation binding: %u requests, %u manual-reference predictions PASS (CPU STUB ONLY, NO NUMERICAL FORWARD)\n",requests,predictions);
#else
    printf("Generic CUDA generation binding: %u requests, %u manual-reference predictions PASS (SYNTHETIC GPU ONLY)\n",requests,predictions);
#endif
    return 0;
}
