/* SPDX-License-Identifier: MIT */
/* Full synthetic text graph on GPU, with actual asynchronous sparse PLE I/O.
 * No original-weight quality, generated-text or throughput claim. */
#include "lie/cuda_qwen_graph.h"
#include "lie/cuda_completion.h"
#include "lie/qwen_ple_io.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CUDA(x) do { cudaError_t ce=(x);if(ce!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(ce));assert(ce==cudaSuccess); } while(0)
static lie_error error;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(s==LIE_OK); }
static lie_io_result io_take(lie_io *q) {
    for(;;) {
        assert(lie_io_drain(q)==LIE_IO_OK);lie_io_result r;lie_io_status s=lie_io_take(q,&r);if(s==LIE_IO_OK)return r;assert(s==LIE_IO_WOULD_BLOCK);
        struct pollfd fd={lie_io_fd(q),POLLIN,0};int n;do { n=poll(&fd,1,10000); } while(n<0 && errno==EINTR);assert(n==1 && (fd.revents&POLLIN));
    }
}
static lie_cuda_qwen_state_view view(lie_cuda_qwen_state *s) { lie_cuda_qwen_state_view v;ok(lie_cuda_qwen_state_borrow(s,&v,&error));return v; }
static lie_cuda_qwen_state_status state(lie_cuda_qwen_state *s) { lie_cuda_qwen_state_status v;ok(lie_cuda_qwen_state_snapshot(s,&v,&error));return v; }
static uint64_t hash_span(uint64_t h,lie_cuda_qwen_state_view v,lie_cuda_span s) {
    if(!s.bytes)return h;
    unsigned char *p=malloc((size_t)s.bytes);assert(p);CUDA(cudaMemcpyAsync(p,s.data,(size_t)s.bytes,cudaMemcpyDeviceToHost,v.stream));CUDA(cudaStreamSynchronize(v.stream));
    for(size_t i=0;i<s.bytes;++i)h=(h^p[i])*UINT64_C(1099511628211);
    free(p);return h;
}
static uint64_t fingerprint(lie_cuda_qwen_state_view v,unsigned bank,unsigned position) {
    uint64_t h=UINT64_C(14695981039346656037);
    for(unsigned i=0;i<2;++i) {
        const lie_cuda_qwen_layer_state *s=&v.layers[i];h=hash_span(h,v,s->recurrent[bank]);h=hash_span(h,v,s->convolution[bank]);
        lie_cuda_span p[]={s->k,s->v,s->k_scales,s->v_scales,s->index_keys};
        for(unsigned j=0;j<5;++j)if(p[j].bytes) { p[j].bytes=p[j].bytes/64*position;h=hash_span(h,v,p[j]); }
        if(s->pooled.bytes)h=hash_span(h,v,(lie_cuda_span){s->pooled.data,(uint64_t)(position/4)*256});
    }
    return hash_span(h,v,v.ple[0].tail[bank]);
}
typedef struct { uint16_t *logits;unsigned rows;uint64_t state_hash; } outcome;
static outcome run(lie_cuda_qwen_graph *g,lie_cuda_qwen_state *s,lie_cuda_completion *completion,lie_io *q,const lie_qwen_ple_weights *ple,unsigned rows,unsigned mode,unsigned last,unsigned fault,unsigned accept) {
    int32_t tokens[33];for(unsigned i=0;i<rows;++i)tokens[i]=(i==3?99:(int32_t)((i%7)+1));
    lie_cuda_qwen_state_status before=state(s);lie_cuda_qwen_state_view v=view(s);uint64_t accepted=fingerprint(v,before.current,before.position);
    lie_cuda_qwen_state_ticket ticket;ok(lie_cuda_qwen_state_begin(s,tokens,rows,&ticket,&error));v=view(s);
    lie_qwen_ngram_info ni;ok(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(ple),&ni,&error));
    unsigned count=rows*ni.heads;uint64_t *ids=malloc((size_t)count*8);assert(ids);
    ok(lie_qwen_ngram_ids(lie_qwen_ple_weights_ngram(ple),v.history,v.tokens,rows,ids,count,&error));
    lie_affine4_layout layout;size_t scratch_bytes;ok(lie_qwen_ple_weights_gather_layout(ple,count,&layout,&scratch_bytes,&error));
    void *host=NULL,*scratch=malloc(scratch_bytes);assert(scratch);CUDA(cudaMallocHost(&host,layout.bytes));
    lie_qwen_ple_read request={.weights=ple,.ids=ids,.count=count,.output=host,.scratch=scratch,.output_bytes=layout.bytes,.scratch_bytes=scratch_bytes};
    ok(lie_cuda_qwen_state_hold(s,&error));lie_io_ticket it;assert(lie_io_submit(q,lie_qwen_ple_read_run,&request,sizeof(request),&it)==LIE_IO_OK);
    if(fault==1)CUDA(cudaMemsetAsync(v.ids.data,0xff,4,v.stream));
    ok(lie_cuda_qwen_graph_begin(g,s,ticket,mode,last,&error));lie_io_result result={0};unsigned took=0,steps=0,waits=0;
    for(;;) {
        lie_cuda_qwen_graph_next next;ok(lie_cuda_qwen_graph_step(g,NULL,0,&next,&error));++steps;
        if(next.progress==LIE_QWEN_GRAPH_PLE) {
            ++waits;assert(next.ple_ordinal==0 && next.ple_bytes==layout.bytes && !took);result=io_take(q);took=1;
            assert(result.status==LIE_OK && !result.cancelled && result.invoked);
            if(fault==2) { ok(lie_cuda_qwen_state_cancel(s,ticket,&error));ok(lie_cuda_qwen_graph_step(g,NULL,0,&next,&error)); }
            else ok(lie_cuda_qwen_graph_step(g,host,layout.bytes,&next,&error));
        }
        if(next.progress==LIE_QWEN_GRAPH_SEALED)break;
    }
    assert(took && waits==1);lie_cuda_completion_ticket ct;ok(lie_cuda_completion_arm(completion,&ct,&error));uint32_t done=0;
    while(!done) {
        struct pollfd f[2]={{lie_cuda_completion_fd(completion,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_completion_fd(completion,LIE_WAKE_WATCHDOG),POLLIN,0}};
        int n;do { n=poll(f,2,10000); } while(n<0 && errno==EINTR);assert(n>0);ok(lie_cuda_completion_observe(completion,ct,&done,&error));
    }
    ok(lie_cuda_qwen_state_poll(s,ticket,&done,&error));assert(done);ok(lie_cuda_completion_retire(completion,ct,&error));
    assert(lie_cuda_qwen_state_resolve(s,ticket,1,&error)==LIE_INVALID); /* Both graph and I/O consumers still hold state. */
    outcome out={0};lie_cuda_span logits;lie_status output=lie_cuda_qwen_graph_logits(g,&logits,&out.rows,&error);
    if(fault)assert(output==(fault==1?LIE_BACKEND_FAILED:LIE_CANCELLED));
    else if(last==LIE_QWEN_HEAD_NONE) { assert(output==LIE_INVALID);out.state_hash=fingerprint(v,1-v.current,before.position+rows); }
    else {
        ok(output);out.logits=malloc(logits.bytes);assert(out.logits);CUDA(cudaMemcpyAsync(out.logits,logits.data,(size_t)logits.bytes,cudaMemcpyDeviceToHost,v.stream));CUDA(cudaStreamSynchronize(v.stream));
        unsigned nonzero=0;for(size_t i=0;i<logits.bytes/2;++i) { uint32_t u=(uint32_t)out.logits[i]<<16;float f;memcpy(&f,&u,4);assert(isfinite(f));nonzero|=(f!=0); }assert(nonzero);
        out.state_hash=fingerprint(v,1-v.current,before.position+rows);
    }
    assert(fingerprint(v,before.current,before.position)==accepted);
    assert(lie_io_release(q,result.ticket)==LIE_IO_OK);ok(lie_cuda_qwen_state_release(s,&error));ok(lie_cuda_qwen_graph_retire(g,&error));
    if(fault) { assert(lie_cuda_qwen_state_resolve(s,ticket,1,&error)==(fault==1?LIE_BACKEND_FAILED:LIE_CANCELLED));accept=0; }
    ok(lie_cuda_qwen_state_resolve(s,ticket,accept,&error));assert(state(s).position==before.position+(accept?rows:0));
    if(accept)assert(fingerprint(view(s),state(s).current,state(s).position)==out.state_hash);
    CUDA(cudaFreeHost(host));free(scratch);free(ids);
    printf("{\"scope\":\"synthetic-complete-GPU-graph\",\"rows\":%u,\"prefill\":%u,\"head_mode\":%u,\"fault\":%u,\"accepted\":%u,\"position\":%u,\"steps\":%u,\"ple_waits\":%u,\"candidate_hash\":\"%016llx\"}\n",rows,mode,last,fault,accept,state(s).position,steps,waits,(unsigned long long)out.state_hash);
    return out;
}
static void suite(lie_cuda_qwen_weights *w,lie_io *q,const lie_qwen_model_weights *host,unsigned rows,unsigned mode) {
    lie_cuda_qwen_state *s=NULL;lie_cuda_qwen_graph *g=NULL,*compact=NULL;
    lie_cuda_qwen_state_options so={64,33,8,0,64u*1024u*1024u,4096};lie_cuda_qwen_graph_options go={33,64,8,0,128u*1024u*1024u};
    ok(lie_cuda_qwen_state_create(lie_qwen_model_weights_config(host),&so,&s,&error));ok(lie_cuda_qwen_graph_create(w,&go,&g,&error));
    lie_cuda_qwen_graph_sizes full_size,compact_size;ok(lie_cuda_qwen_graph_plan(host,&go,&full_size,&error));go.logits_rows=1;
    ok(lie_cuda_qwen_graph_plan(host,&go,&compact_size,&error));assert(compact_size.logits_bytes==129*2 && compact_size.device_bytes<full_size.device_bytes);
    go.device_budget_bytes=compact_size.device_bytes;ok(lie_cuda_qwen_graph_create(w,&go,&compact,&error));
    printf("{\"scope\":\"synthetic-graph-memory\",\"full_device_bytes\":%llu,\"compact_device_bytes\":%llu,\"full_logits_bytes\":%llu,\"compact_logits_bytes\":%llu}\n",(unsigned long long)full_size.device_bytes,(unsigned long long)compact_size.device_bytes,(unsigned long long)full_size.logits_bytes,(unsigned long long)compact_size.logits_bytes);
    lie_cuda_completion *completion=NULL;const lie_wake_options wake={10,4096};ok(lie_cuda_completion_create(view(s).stream,&wake,&completion,&error));
    const lie_qwen_ple_weights *ple=lie_qwen_model_weights_ple(host,0);
    outcome a=run(g,s,completion,q,ple,rows,mode,0,0,0),b=run(g,s,completion,q,ple,rows,mode,0,0,0);
    assert(a.rows==rows && b.rows==rows && a.state_hash==b.state_hash && !memcmp(a.logits,b.logits,(size_t)rows*129*2));free(b.logits);
    b=run(g,s,completion,q,ple,rows,mode,1,0,0);assert(b.rows==1 && a.state_hash==b.state_hash && !memcmp(a.logits+(rows-1)*129,b.logits,129*2));free(b.logits);
    b=run(compact,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_LAST,0,0);assert(b.rows==1 && a.state_hash==b.state_hash && !memcmp(a.logits+(rows-1)*129,b.logits,129*2));free(b.logits);
    if(mode) {
        b=run(g,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,0,0);assert(!b.logits && b.state_hash==a.state_hash);
        b=run(g,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,1,0);assert(!b.logits);
        b=run(g,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,2,0);assert(!b.logits);
        b=run(compact,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,0,0);assert(!b.logits && b.state_hash==a.state_hash);
        b=run(compact,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,1,0);assert(!b.logits);
        b=run(compact,s,completion,q,ple,rows,mode,LIE_QWEN_HEAD_NONE,2,0);assert(!b.logits);
    }
    b=run(g,s,completion,q,ple,rows,mode,0,1,0);assert(!b.logits);b=run(g,s,completion,q,ple,rows,mode,0,2,0);assert(!b.logits);
    b=run(g,s,completion,q,ple,rows,mode,mode?LIE_QWEN_HEAD_NONE:LIE_QWEN_HEAD_ALL,0,1);assert(a.state_hash==b.state_hash);if(!mode)assert(!memcmp(a.logits,b.logits,(size_t)rows*129*2));free(a.logits);free(b.logits);
    a=run(g,s,completion,q,ple,1,0,0,0,0);b=run(g,s,completion,q,ple,1,0,0,1,0);assert(!b.logits);b=run(g,s,completion,q,ple,1,0,0,0,1);
    assert(a.state_hash==b.state_hash && !memcmp(a.logits,b.logits,129*2));free(a.logits);free(b.logits);
    ok(lie_cuda_completion_close(&completion,&error));ok(lie_cuda_qwen_graph_close(&compact,&error));ok(lie_cuda_qwen_graph_close(&g,&error));ok(lie_cuda_qwen_state_close(&s,&error));
}
int main(int argc,char **argv) {
    assert(argc==1 || argc==3 || argc==4);unsigned selected_rows=argc>=3?(unsigned)atoi(argv[1]):0,selected_mode=argc>=3?(unsigned)atoi(argv[2]):0,ple_layer=argc==4?(unsigned)atoi(argv[3]):0;
    assert(ple_layer<2 && (argc==1 || (selected_rows && selected_rows<=33 && selected_mode<=1)));
    qwen_model_fixture f;qwen_model_fixture_create_ple_at(&f,ple_layer);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;lie_cuda_qwen_weights *weights=NULL;
    ok(lie_weight_index_open(f.directory,&idx,&error));ok(lie_qwen_model_weights_bind(idx,&f.config,&host,&error));ok(lie_qwen_model_weights_verify(host,&error));
    const lie_cuda_qwen_weight_options budget={128u*1024u*1024u,32u*1024u*1024u};ok(lie_cuda_qwen_weights_create(host,&budget,&weights,&error));
    for(unsigned i=0;i<4;++i)ok(lie_cuda_qwen_weights_load(weights,i,&error));
    lie_io *q=NULL;const lie_io_options io={2,sizeof(lie_qwen_ple_read),65536,0};assert(lie_io_create(&io,&q)==LIE_IO_OK);
    if(selected_rows)suite(weights,q,host,selected_rows,selected_mode);
    else { const unsigned rows[]={1,7,33};for(unsigned mode=0;mode<2;++mode)for(unsigned i=0;i<3;++i)suite(weights,q,host,rows[i],mode); }
    assert(lie_io_stop(q)==LIE_IO_OK);
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_io_state state;assert(lie_io_snapshot(q,&state)==LIE_IO_OK);if(state.worker_done)break;struct pollfd p={lie_io_fd(q),POLLIN,0};assert(poll(&p,1,10000)==1); }
    assert(lie_io_close(&q)==LIE_IO_OK);ok(lie_cuda_qwen_weights_close(&weights,&error));lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    puts("Full synthetic GPU graph, async PLE, exact rollback/recovery and PP-to-TG transition: PASS");return 0;
}
