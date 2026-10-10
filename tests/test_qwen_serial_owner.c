/* SPDX-License-Identifier: MIT */
/* Actual complete C17 owners over inert/refusing DEVICE endpoints. Tests
 * admission, launch/borrow ownership and teardown only, never neural forward. */
#define LIE_QWEN_COLLECTIVE_FIXTURE_MAIN prior_serial_collective_fixture_main
#define lie_cuda_window_shift_serial_guard_enqueue prior_serial_shift
#include "test_qwen_collective.c"
#undef lie_cuda_window_shift_serial_guard_enqueue
#include "cuda_qwen_serial_internal.h"

cudaError_t cudaDeviceSynchronize(void) {return cudaStreamSynchronize(compute_stream);}
cudaError_t cudaStreamBeginCapture(cudaStream_t s,int mode) {(void)s;(void)mode;return cudaErrorUnknown;}
cudaError_t cudaStreamEndCapture(cudaStream_t s,cudaGraph_t *out) {(void)s;*out=NULL;return cudaErrorUnknown;}
cudaError_t cudaStreamIsCapturing(cudaStream_t s,cudaStreamCaptureStatus *out) {(void)s;*out=cudaStreamCaptureStatusNone;return cudaSuccess;}
cudaError_t cudaGraphLaunch(cudaGraphExec_t x,cudaStream_t s) {(void)x;(void)s;return cudaErrorUnknown;}
cudaError_t cudaGraphGetNodes(cudaGraph_t g,void **nodes,size_t *count) {(void)g;(void)nodes;(void)count;return cudaErrorUnknown;}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *x,cudaGraph_t g,unsigned long long f) {(void)g;(void)f;*x=NULL;return cudaErrorUnknown;}
cudaError_t cudaGraphDestroy(cudaGraph_t g) {(void)g;return cudaErrorUnknown;}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t g) {(void)g;return cudaErrorUnknown;}
lie_status lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span g,lie_error *e) {
    (void)a;(void)g;if(e)snprintf(e->message,sizeof(e->message),"Serial numerical GDN is unselected in this HOST owner fixture");return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_window_shift_serial_guard_enqueue(const lie_cuda_window_shift_serial_args *a,lie_cuda_span g,lie_error *e) {
    (void)a;(void)g;if(e)snprintf(e->message,sizeof(e->message),"Serial numerical window shift is unselected in this HOST owner fixture");return LIE_BACKEND_FAILED;
}
lie_wake *lie_qwen_ple_pipeline_wake(const lie_qwen_ple_pipeline *p) {(void)p;return NULL;}
static unsigned pages_ready,pages_locked;static lie_status pages_lock_status;
/* Explicit phase-only endpoint. Real mapping/I/O/lock bodies are independently
 * exercised by table-pages-original-startup-cpu, never by this inert State. */
lie_status lie_qwen_ple_pipeline_startup_ready(lie_qwen_ple_pipeline *p,lie_error *e) {(void)e;assert(p==(void *)3);return pages_ready?LIE_OK:LIE_INVALID;}
lie_status lie_qwen_ple_pipeline_startup_lock(lie_qwen_ple_pipeline *p,uint64_t budget,uint64_t estimate,lie_error *e) {
    (void)e;assert(p==(void *)3 && budget==100 && estimate==90 && streams==1 && weight_pins && pipeline_pins);++pages_locked;return pages_lock_status;
}
lie_status lie_qwen_ple_pipeline_admit(lie_qwen_ple_pipeline *p,uint32_t next,uint32_t *yes,lie_error *e) {
    (void)p;(void)e;assert(next<=1);*yes=!(reads[0].active || reads[1].active);return LIE_OK;
}
static lie_cuda_qwen_serial_options serial_options(void) {
    return (lie_cuda_qwen_serial_options){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qwen_serial_options),.prefetch=1,
        .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),1024,6,64,8,UINT64_MAX,UINT64_MAX,UINT64_MAX}};
}
static lie_cuda_completion *serial_completion(void) {
    lie_cuda_completion *c=NULL;lie_wake_options o={8,8192};require(lie_cuda_completion_create(compute_stream,&o,&c,NULL),NULL);return c;
}
static lie_cuda_memory *serial_memory(void) {
    lie_cuda_memory_options o={.abi_version=1,.struct_bytes=sizeof(o),
        .pool={1,sizeof(lie_cache_pool_options),512,128,UINT64_C(64)<<30},.metadata_budget_bytes=UINT64_MAX};
    lie_cuda_memory *m=NULL;assert(lie_cuda_memory_create_queued(&o,128,&m,NULL)==LIE_OK);return m;
}
static void *foreign_serial(void *arg) {
    lie_cuda_qwen_serial_status s;assert(lie_cuda_qwen_serial_snapshot(arg,&s,NULL)==LIE_WRONG_OWNER);return NULL;
}
int main(void) {
    model();lie_error e={0};unsigned boundaries=0;
    for(unsigned failed=0;failed<2;++failed) {
        lie_cuda_memory *m=serial_memory();lie_cuda_completion *completion=serial_completion();lie_cuda_qwen_serial_engine *g=NULL;
        lie_cuda_qwen_serial_engine_options o={.abi_version=1,.struct_bytes=sizeof(o),.serial=serial_options(),.request={1,sizeof(o.request),16,2,.7}};
        pages_ready=0;pages_locked=0;
        assert(lie_cuda_qwen_serial_engine_create_tables((void *)1,m,(void *)2,(void *)3,completion,&o,NULL,100,90,&g,&e)==LIE_INVALID && !g && !weight_pins && !pipeline_pins);
        pages_ready=1;assert(lie_cuda_qwen_serial_engine_create_tables((void *)1,m,(void *)2,(void *)3,completion,&o,NULL,89,90,&g,&e)==LIE_INVALID && !g);
        require(lie_cuda_qwen_serial_engine_create_tables((void *)1,m,(void *)2,(void *)3,completion,&o,NULL,100,90,&g,&e),&e);
        assert(g->phase==LIE_QENGINE_PAGES && !g->warm && !g->request && !pages_locked);
        pages_lock_status=failed?LIE_BACKEND_FAILED:LIE_OK;
        assert(lie_cuda_qwen_serial_engine_step(g,&e)==pages_lock_status && pages_locked==1);
        assert(g->phase==(failed?LIE_QENGINE_FAILED:LIE_QENGINE_GRAPHS) && !g->warm && !g->request);
        require(lie_cuda_qwen_serial_engine_abort(g,&e),&e);require(lie_cuda_qwen_serial_engine_close(&g,&e),&e);
        require(lie_cuda_completion_close(&completion,&e),&e);clean(&m);assert(!weight_pins && !pipeline_pins);
    }
    for(unsigned graphs=0;graphs<2;++graphs)for(unsigned steps=0;steps<3;++steps) {
        lie_cuda_memory *m=serial_memory();lie_cuda_completion *completion=serial_completion();lie_cuda_qwen_serial_engine *g=NULL;
        lie_cuda_qwen_serial_engine_options o={.abi_version=1,.struct_bytes=sizeof(o),.graphs=graphs,
            .serial=serial_options(),.request={1,sizeof(o.request),16,2,.7}};
        require(lie_cuda_qwen_serial_engine_create((void *)1,m,(void *)2,(void *)3,completion,&o,NULL,&g,&e),&e);
        assert(streams==1);
        lie_cuda_qwen_serial_engine_status s;require(lie_cuda_qwen_serial_engine_snapshot(g,&s,&e),&e);
        assert(s.phase==LIE_QENGINE_GRAPHS && s.model && !s.warm && !s.request);
        assert(lie_cuda_qwen_serial_engine_close(&g,&e)==LIE_INVALID && g);
        assert(lie_cuda_qwen_serial_engine_snapshot(g,(void *)g,&e)==LIE_INVALID);
        assert(lie_cuda_qwen_serial_reset(g->model,&e)==LIE_INVALID);
        assert(lie_cuda_qwen_serial_engine_clear_prefixes(g,&e)==LIE_INVALID);
        for(unsigned i=0;i<steps;++i)require(lie_cuda_qwen_serial_engine_step(g,&e),&e);
        require(lie_cuda_qwen_serial_engine_snapshot(g,&s,&e),&e);
        assert(s.phase==(steps==0?LIE_QENGINE_GRAPHS:steps==1?LIE_QENGINE_WARM_BEGIN:LIE_QENGINE_WARM));
        if(steps==2)assert(g->warm && g->warm->rows==83 && g->warm->keep_at==82 && !g->warm->sample);
        require(lie_cuda_qwen_serial_engine_abort(g,&e),&e);require(lie_cuda_qwen_serial_engine_close(&g,&e),&e);
        require(lie_cuda_completion_close(&completion,&e),&e);clean(&m);
        assert(!weight_pins && !pipeline_pins && !reads[0].active && !reads[1].active);++boundaries;
    }
    for(unsigned drafts=0;drafts<2;++drafts) {
        lie_cuda_memory *m=serial_memory();lie_cuda_completion *completion=serial_completion();lie_cuda_qwen_serial *p=NULL,*twin=NULL;
        lie_cuda_qwen_serial_options o=serial_options();require(lie_cuda_qwen_serial_create((void *)1,m,(void *)2,(void *)3,completion,&o,&p,&e),&e);
        require(lie_cuda_qwen_serial_twin(p,&twin,&e),&e);
        assert(twin->resources->state_view.states[0].conv.data!=p->resources->state_view.states[0].conv.data);
        assert(lie_cuda_qwen_serial_close(&p,&e)==LIE_INVALID && p);
        require(lie_cuda_qwen_serial_close(&twin,&e),&e);
        pthread_t thread;assert(!pthread_create(&thread,NULL,foreign_serial,p) && !pthread_join(thread,NULL));
        lie_cuda_qwen_serial_request *q=NULL;lie_cuda_qwen_serial_request_options rq={1,sizeof(rq),16,2,.7};
        require(lie_cuda_qwen_serial_request_create(p,&rq,NULL,&q,&e),&e);
        require(lie_cuda_qwen_serial_cache_clear(q->cache,&e),&e);
        int32_t ids[]={1,2,3,4};lie_cuda_qwen_serial_request_input in={.abi_version=1,.struct_bytes=sizeof(in),.rows=4,
            .stop_eos=1,.drafts=drafts,.maximum_tokens=16,.tokens=ids,
            .sample={.abi_version=1,.struct_bytes=sizeof(lie_cuda_qwen_serial_sample_options),.sampling={{123,0,1,0},0,1}}};
        require(lie_cuda_qwen_serial_request_begin(q,&in,&e),&e);
        ids[0]=7;assert(q->tokens[0]==1 && q->rows==4 && q->count==16);
        assert(lie_cuda_qwen_serial_request_begin(q,&in,&e)==LIE_INVALID);
        assert(lie_cuda_qwen_serial_cache_clear(q->cache,&e)==LIE_INVALID);
        lie_cuda_qwen_serial_request_status status;require(lie_cuda_qwen_serial_request_snapshot(q,&status,&e),&e);
        assert(q->active && status.position==0 && !status.io_waiting);
        require(lie_cuda_qwen_serial_request_abort(q,&e),&e);require(lie_cuda_qwen_serial_request_close(&q,&e),&e);
        require(lie_cuda_qwen_serial_close(&p,&e),&e);require(lie_cuda_completion_close(&completion,&e),&e);clean(&m);
        assert(!weight_pins && !pipeline_pins);
    }
    for(unsigned failure=1;failure<=24;++failure) {
        lie_cuda_memory *m=serial_memory();lie_cuda_completion *completion=serial_completion();lie_cuda_qwen_serial *p=NULL;
        lie_cuda_qwen_serial_options o=serial_options();calls=0;fail_at=failure;
        lie_status r=lie_cuda_qwen_serial_create((void *)1,m,(void *)2,(void *)3,completion,&o,&p,&e);
        assert(r!=LIE_OK);fail_at=0;
        require(lie_cuda_qwen_serial_close(&p,&e),&e);require(lie_cuda_completion_close(&completion,&e),&e);clean(&m);
        assert(!weight_pins && !pipeline_pins && !reads[0].active && !reads[1].active);
    }
    lie_qwen_ngram_destroy(&ngram);
    printf("CPU complete serial controller: %u startup boundaries, primary/twin/request admission, 24 constructor failures and checked abort; no SDK/GPU/model qualification\n",boundaries);
    return 0;
}
