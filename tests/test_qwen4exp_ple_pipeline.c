/* SPDX-License-Identifier: MIT */
/* Real C I/O queues/read-ahead; synthetic row reader, never model inference. */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen4exp_ple_pipeline.h"
#include <assert.h>
#include <poll.h>
#include <stdatomic.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

struct lie_qwen4exp_ple_table { atomic_uint calls,entered,gate,active; };
lie_status lie_qwen4exp_ple_table_gather_layout(const lie_qwen4exp_ple_table *t,
    uint32_t count,size_t *output,size_t *scratch,lie_error *e) {
    (void)e;if(!t||!count||count>256)return LIE_INVALID;
    *output=(size_t)count*2;*scratch=64;return LIE_OK;
}
typedef struct { const uint32_t *ids;uint16_t *output;uint32_t count,stride; } batch;
static lie_status read_one(void *opaque,uint32_t index,lie_error *e) {
    (void)e;batch *b=opaque;
    for(uint32_t i=index;i<b->count;i+=b->stride)b->output[i]=(uint16_t)b->ids[i];
    return LIE_OK;
}
lie_status lie_qwen4exp_ple_table_gather(lie_qwen4exp_ple_table *t,const uint32_t *ids,
    uint32_t count,void *output,size_t output_bytes,void *scratch,size_t scratch_bytes,
    const lie_io_batch *io,lie_row_read_stats *stats,lie_error *e) {
    assert(output_bytes>=count*2u&&scratch&&scratch_bytes>=64);
    assert(atomic_fetch_add(&t->active,1)==0); /* source whole-gather mutex */
    atomic_fetch_add(&t->calls,1);atomic_store(&t->entered,1);
    while(atomic_load(&t->gate)) {const struct timespec tick={0,100000};nanosleep(&tick,NULL);}
    assert((io!=NULL)==(count>=256u));
    uint32_t jobs=io?64u:1u;batch b={ids,output,count,jobs};lie_status s=LIE_OK;
    if(ids[0]==33u)s=LIE_BACKEND_FAILED;
    else if(io)s=io->run(io->context,jobs,read_one,&b,e);
    else for(uint32_t i=0;i<jobs;++i) {
        s=read_one(&b,i,e);if(s!=LIE_OK)break;
    }
    memset(stats,0,sizeof(*stats));atomic_fetch_sub(&t->active,1);return s;
}
static void wait_io(lie_qwen4exp_ple_pipeline *p) {
    struct pollfd fds[2]={{lie_qwen4exp_ple_pipeline_fd(p,0),POLLIN,0},
        {lie_qwen4exp_ple_pipeline_fd(p,1),POLLIN,0}};
    assert(poll(fds,2,1000)>=0);lie_error e={0};
    assert(lie_qwen4exp_ple_pipeline_drain(p,&e)==LIE_OK);
}
static lie_qwen4exp_ple_pipeline_result await(lie_qwen4exp_ple_pipeline *p,lie_read_ahead_ticket t) {
    lie_error e={0};lie_qwen4exp_ple_pipeline_result r;
    for(;;) {
        assert(lie_qwen4exp_ple_pipeline_observe(p,t,&r,&e)==LIE_OK);
        if(r.ready)return r;
        wait_io(p);
    }
}
int main(void) {
    alarm(15);lie_error e={0};lie_qwen4exp_ple_table table={0};
    lie_io_options q={2,lie_read_ahead_argument_bytes(),SIZE_MAX,1};lie_io *direct=NULL;
    assert(lie_io_create(&q,&direct)==LIE_IO_OK);
    uint16_t storage[4][256];void *outputs[4];for(unsigned i=0;i<4;++i)outputs[i]=storage[i];
    lie_qwen4exp_ple_pipeline_options o={256,3,UINT64_MAX};
    lie_qwen4exp_ple_pipeline_sizes z;
    assert(lie_qwen4exp_ple_pipeline_plan(&table,&o,&z,&e)==LIE_OK);
    assert(z.background_workers==3&&z.worker_stack_bytes==3*LIE_IO_WORKER_STACK_BYTES);
    assert(z.borrowed_output_bytes==2048);
    o.host_budget_bytes=z.own_host_bytes+z.worker_stack_bytes-1u;
    lie_qwen4exp_ple_pipeline *p=NULL;
    assert(lie_qwen4exp_ple_pipeline_create(&table,direct,outputs,512,&o,&p,&e)==LIE_RESOURCE_LIMIT&&!p);
    ++o.host_budget_bytes;
    void *aliased[4]={storage[0],storage[0]+1,storage[2],storage[3]};
    assert(lie_qwen4exp_ple_pipeline_create(&table,direct,aliased,512,&o,&p,&e)==LIE_INVALID&&!p);
    assert(lie_qwen4exp_ple_pipeline_create(&table,direct,outputs,512,&o,&p,&e)==LIE_OK);
    assert(lie_qwen4exp_ple_pipeline_fd(p,0)!=lie_qwen4exp_ple_pipeline_fd(p,1));
    uint32_t future[]={11,12,13},current[]={21,22};uint32_t accepted=0;
    atomic_store(&table.gate,1);
    assert(lie_qwen4exp_ple_pipeline_prefetch(p,future,3,&accepted,&e)==LIE_OK&&accepted);
    while(!atomic_load(&table.entered)) {const struct timespec tick={0,100000};nanosleep(&tick,NULL);}
    /* Exact-key duplicate does not enqueue; key copy survives caller edits. */
    assert(lie_qwen4exp_ple_pipeline_prefetch(p,future,3,&accepted,&e)==LIE_OK&&accepted);
    future[0]=99;
    lie_read_ahead_ticket current_ticket,hit;
    assert(lie_qwen4exp_ple_pipeline_gather(p,current,2,&current_ticket,&accepted,&e)==LIE_OK&&accepted);
    assert(lie_qwen4exp_ple_pipeline_release(p,current_ticket,&e)==LIE_INVALID);
    assert(lie_qwen4exp_ple_pipeline_close(&p,&e)==LIE_INVALID&&p);
    lie_read_ahead_state state;
    assert(lie_qwen4exp_ple_pipeline_snapshot(p,&state,&e)==LIE_OK&&!state.stopping);
    atomic_store(&table.gate,0);
    lie_qwen4exp_ple_pipeline_result r=await(p,current_ticket);
    assert(r.status==LIE_OK&&!r.cancelled&&r.bytes==4);
    assert(((const uint16_t *)r.data)[0]==21&&((const uint16_t *)r.data)[1]==22);
    assert(lie_qwen4exp_ple_pipeline_release(p,current_ticket,&e)==LIE_OK);
    future[0]=11;
    assert(lie_qwen4exp_ple_pipeline_gather(p,future,3,&hit,&accepted,&e)==LIE_OK&&accepted);
    r=await(p,hit);assert(r.status==LIE_OK&&r.bytes==6&&((const uint16_t *)r.data)[0]==11);
    assert(atomic_load(&table.calls)==2);
    assert(lie_qwen4exp_ple_pipeline_snapshot(p,&state,&e)==LIE_OK&&state.hits==1&&state.misses==1&&state.duplicates==1);
    assert(lie_qwen4exp_ple_pipeline_release(p,hit,&e)==LIE_OK);
    assert(lie_qwen4exp_ple_pipeline_observe(p,hit,&r,&e)==LIE_INVALID);
    /* Same prefix with a different length is a different exact key. */
    assert(lie_qwen4exp_ple_pipeline_gather(p,future,2,&hit,&accepted,&e)==LIE_OK&&accepted);
    r=await(p,hit);assert(r.status==LIE_OK&&r.bytes==4&&atomic_load(&table.calls)==3);
    assert(lie_qwen4exp_ple_pipeline_release(p,hit,&e)==LIE_OK);
    uint32_t bad[]={33};
    assert(lie_qwen4exp_ple_pipeline_prefetch(p,bad,1,&accepted,&e)==LIE_OK&&accepted);
    assert(lie_qwen4exp_ple_pipeline_gather(p,bad,1,&hit,&accepted,&e)==LIE_OK&&accepted);
    r=await(p,hit);assert(r.status==LIE_BACKEND_FAILED&&!r.data&&!r.bytes);
    assert(lie_qwen4exp_ple_pipeline_release(p,hit,&e)==LIE_OK);
    /* Source threshold: decode-sized and 255-row requests stay on the
     * asynchronous caller; 256 rows retain the persistent helper pool. */
    uint32_t boundary[256];for(uint32_t i=0;i<256;++i)boundary[i]=1000u+i;
    const uint32_t counts[]={64,255,256};
    for(unsigned c=0;c<3;++c) {
        assert(lie_qwen4exp_ple_pipeline_gather(p,boundary,counts[c],&hit,&accepted,&e)==LIE_OK&&accepted);
        r=await(p,hit);assert(r.status==LIE_OK&&r.bytes==counts[c]*2u);
        for(uint32_t i=0;i<counts[c];++i)assert(((const uint16_t *)r.data)[i]==boundary[i]);
        assert(lie_qwen4exp_ple_pipeline_release(p,hit,&e)==LIE_OK);
    }
    /* Close retires unconsumed futures, preserving the borrowed direct lane. */
    assert(lie_qwen4exp_ple_pipeline_prefetch(p,current,2,&accepted,&e)==LIE_OK&&accepted);
    for(;;) {
        lie_status s=lie_qwen4exp_ple_pipeline_close(&p,&e);if(s==LIE_OK)break;
        assert(s==LIE_INVALID&&p);wait_io(p);
    }
    lie_io_state qs;assert(lie_io_snapshot(direct,&qs)==LIE_IO_OK&&!qs.stopping&&!qs.borrowed&&!qs.running);
    assert(lie_io_stop(direct)==LIE_IO_OK);
    while(lie_io_close(&direct)==LIE_IO_BUSY) {
        struct pollfd fd={lie_io_fd(direct),POLLIN,0};assert(poll(&fd,1,1000)>=0);assert(lie_io_drain(direct)==LIE_IO_OK);
    }
    assert(!direct);return 0;
}
