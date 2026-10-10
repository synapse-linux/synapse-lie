/* SPDX-License-Identifier: MIT */
/* Async sparse table bytes and optional GPU staging. No model forward. */
#include "lie/qwen_ple_io.h"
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
#ifdef LIE_IO_CUDA
#include <cuda_runtime_api.h>
#define CUDA(x) do { cudaError_t ce=(x);if(ce!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(ce));assert(ce==cudaSuccess); } while(0)
#endif
static pthread_t owner;
static atomic_uint reads,fail_read,track;
static pthread_mutex_t gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static unsigned block_read,released;
static int notice;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *out,size_t n,off_t offset) {
    if(atomic_load(&track)) {
        assert(!pthread_equal(owner,pthread_self()));unsigned at=atomic_fetch_add(&reads,1)+1;
        pthread_mutex_lock(&gate);
        if(at==block_read) { uint64_t one=1;assert(write(notice,&one,8)==8);while(!released)pthread_cond_wait(&changed,&gate); }
        pthread_mutex_unlock(&gate);
        if(at==atomic_load(&fail_read)) { errno=EIO;return -1; }
    }
    return __real_pread(fd,out,n,offset);
}
static void wait_fd(int fd) { struct pollfd p={fd,POLLIN,0};int n;do { n=poll(&p,1,5000); } while(n<0 && errno==EINTR);assert(n==1 && (p.revents&POLLIN)); }
static lie_io_result take(lie_io *q) {
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_io_result r;lie_io_status s=lie_io_take(q,&r);if(s==LIE_IO_OK)return r;assert(s==LIE_IO_WOULD_BLOCK);wait_fd(lie_io_fd(q)); }
}
static void stop(lie_io **q) {
    assert(lie_io_stop(*q)==LIE_IO_OK);
    for(;;) { assert(lie_io_drain(*q)==LIE_IO_OK);lie_io_state s;assert(lie_io_snapshot(*q,&s)==LIE_IO_OK);if(s.worker_done)break;wait_fd(lie_io_fd(*q)); }
    assert(lie_io_close(q)==LIE_IO_OK);
}
static lie_error error;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(s==LIE_OK); }
static void *output_alloc(size_t n) {
#ifdef LIE_IO_CUDA
    void *p=NULL;CUDA(cudaMallocHost(&p,n));return p;
#else
    void *p=malloc(n);assert(p);return p;
#endif
}
static void output_free(void *p) {
#ifdef LIE_IO_CUDA
    CUDA(cudaFreeHost(p));
#else
    free(p);
#endif
}
static void run(const lie_qwen_ple_weights *weights,unsigned rows,int original,unsigned workers) {
    lie_qwen_ngram_info ni;ok(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(weights),&ni,&error));
    uint32_t count=rows*ni.heads;uint64_t *ids=malloc((size_t)count*8);assert(ids);
    int32_t history[LIE_QWEN_NGRAM_MAX],tokens[33];for(unsigned i=0;i<ni.n-1;++i)history[i]=(int32_t)ni.eos;
    for(unsigned i=0;i<rows;++i)tokens[i]=(i==5 || i==17)?(int32_t)ni.eos:(int32_t)((i%11)+3);
    ok(lie_qwen_ngram_ids(lie_qwen_ple_weights_ngram(weights),history,tokens,rows,ids,count,&error));
    lie_affine4_layout layout;size_t scratch_bytes;ok(lie_qwen_ple_weights_gather_layout(weights,count,&layout,&scratch_bytes,&error));
    void *expected=malloc(layout.bytes),*scratch=malloc(scratch_bytes);assert(expected && scratch);lie_affine4_gather_stats stats;
    ok(lie_qwen_ple_weights_gather(weights,ids,count,expected,layout.bytes,scratch,scratch_bytes,&stats,&error));
    lie_io *q=NULL;lie_io_options options={2,sizeof(lie_qwen_ple_read),SIZE_MAX,workers};assert(lie_io_create(&options,&q)==LIE_IO_OK);
    lie_qwen_ple_read req={.weights=weights,.ids=ids,.count=count,.output=output_alloc(layout.bytes),.scratch=scratch,.output_bytes=layout.bytes,.scratch_bytes=scratch_bytes};
    lie_io_ticket ticket;atomic_store(&reads,0);atomic_store(&track,1);
    assert(lie_io_submit(q,lie_qwen_ple_read_run,&req,sizeof(req),&ticket)==LIE_IO_OK);
    lie_io_result result=take(q);assert(result.status==LIE_OK && result.invoked && !result.cancelled);
    const lie_qwen_ple_read *copied=result.arguments;assert(copied!=&req && !memcmp(copied->output,expected,layout.bytes) && !memcmp(&copied->stats,&stats,sizeof(stats)));
    unsigned calls=atomic_load(&reads);assert(calls==stats.read_calls && calls>0);atomic_store(&track,0);
    unsigned staged=0;
#ifdef LIE_IO_CUDA
    cudaStream_t stream;cudaEvent_t event;void *device=NULL,*back=malloc(layout.bytes);assert(back);
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CUDA(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));CUDA(cudaMalloc(&device,layout.bytes));
    CUDA(cudaMemcpyAsync(device,copied->output,layout.bytes,cudaMemcpyHostToDevice,stream));CUDA(cudaEventRecord(event,stream));
    /* The queue cannot retire the descriptor while the consumer owns its loan,
     * irrespective of whether this short copy has already physically finished. */
    assert(lie_io_stop(q)==LIE_IO_OK && lie_io_close(&q)==LIE_IO_BUSY);
    CUDA(cudaEventSynchronize(event));CUDA(cudaMemcpyAsync(back,device,layout.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
    assert(!memcmp(back,expected,layout.bytes));staged=1;free(back);CUDA(cudaFree(device));CUDA(cudaEventDestroy(event));CUDA(cudaStreamDestroy(stream));
#endif
    assert(lie_io_release(q,ticket)==LIE_IO_OK);stop(&q);
    unsigned injected=0;
    if(!original) {
        assert(lie_io_create(&options,&q)==LIE_IO_OK);atomic_store(&track,1);
        for(unsigned i=1;i<=calls;++i) {
            atomic_store(&reads,0);atomic_store(&fail_read,i);memset(req.output,0xa5,layout.bytes);
            assert(lie_io_submit(q,lie_qwen_ple_read_run,&req,sizeof(req),&ticket)==LIE_IO_OK);result=take(q);copied=result.arguments;
            assert(result.status==LIE_BACKEND_FAILED && result.invoked && !result.cancelled && result.error.message[0] && !copied->stats.source_bytes);
            assert(lie_io_release(q,ticket)==LIE_IO_OK);++injected;
        }
        atomic_store(&fail_read,0);atomic_store(&reads,0);
        pthread_mutex_lock(&gate);block_read=1;released=0;pthread_mutex_unlock(&gate);
        assert(lie_io_submit(q,lie_qwen_ple_read_run,&req,sizeof(req),&ticket)==LIE_IO_OK);wait_fd(notice);uint64_t v;assert(read(notice,&v,8)==8 && v==1);
        /* The second request has independent mutable buffers, even though its
         * cancellation wins before callback dispatch. */
        lie_qwen_ple_read second=req;second.output=output_alloc(layout.bytes);second.scratch=malloc(scratch_bytes);assert(second.scratch);
        lie_io_ticket queued;assert(lie_io_submit(q,lie_qwen_ple_read_run,&second,sizeof(second),&queued)==LIE_IO_OK);
        assert(lie_io_cancel(q,queued)==LIE_IO_OK && lie_io_cancel(q,ticket)==LIE_IO_OK);
        assert(lie_io_close(&q)==LIE_IO_BUSY);
        pthread_mutex_lock(&gate);released=1;pthread_cond_signal(&changed);pthread_mutex_unlock(&gate);
        result=take(q);assert(result.invoked && result.cancelled && result.status==LIE_OK && !memcmp(req.output,expected,layout.bytes));
        lie_io_result skipped=take(q);assert(skipped.status==LIE_CANCELLED && skipped.cancelled && !skipped.invoked && atomic_load(&reads)==calls);
        assert(lie_io_release(q,ticket)==LIE_IO_OK && lie_io_release(q,queued)==LIE_IO_OK);
        pthread_mutex_lock(&gate);block_read=0;pthread_mutex_unlock(&gate);
        output_free(second.output);free(second.scratch);
        assert(lie_io_submit(q,lie_qwen_ple_read_run,&req,sizeof(req),&ticket)==LIE_IO_OK);result=take(q);
        assert(result.status==LIE_OK && !result.cancelled && !memcmp(req.output,expected,layout.bytes));assert(lie_io_release(q,ticket)==LIE_IO_OK);
        atomic_store(&track,0);stop(&q);
    }
    printf("{\"scope\":\"%s-sparse-PLE-I/O\",\"workers\":%u,\"tokens\":%u,\"head_rows\":%u,\"unique_rows\":%llu,\"source_bytes_per_gather\":%llu,\"staged_bytes\":%zu,\"worker_read_calls\":%u,\"exact\":true,\"gpu_transfer_exact\":%u,\"injected_read_failures\":%u}\n",original?"original":"synthetic",workers,rows,count,(unsigned long long)stats.unique_rows,(unsigned long long)stats.source_bytes,layout.bytes,calls,staged,injected);
    output_free(req.output);free(expected);free(scratch);free(ids);
}
int main(int argc,char **argv) {
    assert(argc==1 || argc==2);owner=pthread_self();notice=eventfd(0,EFD_CLOEXEC);assert(notice>=0);
    qwen_model_fixture fixture;lie_qwen_mlx_config config;lie_weight_index *index=NULL;lie_qwen_ple_weights *weights=NULL;
    if(argc==1) { qwen_model_fixture_create(&fixture);config=fixture.config;ok(lie_weight_index_open(fixture.directory,&index,&error)); }
    else { ok(lie_weight_index_open(argv[1],&index,&error));ok(lie_qwen_mlx_config_load(index,&config,&error)); }
    ok(lie_qwen_ple_weights_open(index,&config,0,&weights,&error));ok(lie_qwen_ple_weights_check(weights,&error));
    const unsigned workers[]={1,16,64};for(unsigned i=0;i<3;++i) { run(weights,1,argc==2,workers[i]);run(weights,33,argc==2,workers[i]); }
    lie_qwen_ple_weights_close(&weights);lie_weight_index_close(&index);if(argc==1)qwen_model_fixture_close(&fixture);close(notice);return 0;
}
