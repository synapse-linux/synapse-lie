/* SPDX-License-Identifier: MIT */
/* Real C17 graph owner, selector, observer and submitter; recorded backend
 * operations only. No HIP call, model forward or device performance claim. */
#include "lie/qwen_q8_generic_cu.h"
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_gpu_graphs *owner;
    void *stream;
    bool capturing,fail_end,fail_end_open;
    unsigned begins,ends,launches,bodies;
} backend;
static unsigned residency_calls,enqueue_calls,policy_cases,observer_cases;
static int residency_error,enqueue_error;
static const void *weights=(void *)(uintptr_t)0x10000000;
static const void *input=(void *)(uintptr_t)0x20000000;
static float *output=(float *)(uintptr_t)0x30000000;
static lie_status begin(void *raw,lie_error *e) {
    (void)e;backend *b=raw;assert(!b->capturing);b->capturing=true;++b->begins;return LIE_OK;
}
static lie_status end(void *raw,void **graph,bool *ended,lie_error *e) {
    (void)e;backend *b=raw;assert(b->capturing);++b->ends;
    if(b->fail_end_open){*ended=false;return LIE_BACKEND_FAILED;}
    b->capturing=false;*ended=true;
    if(b->fail_end)return LIE_BACKEND_FAILED;
    *graph=b;return LIE_OK;
}
static lie_status instantiate(void *raw,void *graph,void **exec,lie_error *e) {
    (void)e;assert(raw==graph);*exec=graph;return LIE_OK;
}
static lie_status drop(void *raw,void *handle,lie_error *e) {
    (void)e;assert(raw==handle);return LIE_OK;
}
static lie_status launch(void *raw,void *exec,lie_error *e) {
    (void)e;backend *b=raw;assert(exec==b);++b->launches;return LIE_OK;
}
static lie_status drain(void *raw,lie_error *e) {(void)raw;(void)e;return LIE_OK;}
static void open_backend(backend *b,void *stream) {
    *b=(backend){.stream=stream};
    const lie_gpu_graph_operations ops={b,begin,end,instantiate,drop,drop,launch,drain};
    const lie_gpu_graph_options options={LIE_GPU_GRAPHS_ABI,sizeof(options),0,{0}};
    assert(lie_gpu_graphs_open(0,stream,&ops,&options,&b->owner,NULL)==LIE_OK);
}
static void close_backend(backend *b) {
    assert(lie_gpu_graphs_close(&b->owner,NULL)==LIE_OK&&!b->owner&&!b->capturing);
    assert(lie_gpu_graphs_current_body_route(b->stream)==LIE_GPU_GRAPH_BODY_UNKNOWN);
}
int lie_hip_qwen_q8_generic_cu_resident(void) {
    ++residency_calls;return residency_error;
}
int lie_hip_qwen_q8_generic_cu_enqueue(const void *w,const void *x,float *y,
    const lie_qwen_dense_request *r,bool ordinary,void *stream) {
    assert(w==weights&&x==input&&y==output);
    assert(lie_qwen_q8_generic_cu_eligible(r,ordinary,
        lie_gpu_graphs_current_body_route(stream)));
    ++enqueue_calls;return enqueue_error;
}
static void policy(void) {
    const uint32_t shapes[][2]={{128,2560},{512,2560},{2560,640},{2560,6144},
        {2560,2560},{10240,2560},{16384,2560},{248320,2560},{0,0},{13,96}};
    const uint32_t types[]={LIE_GGUF_Q8_0,LIE_GGUF_F32,LIE_GGUF_F16,LIE_GGUF_BF16,UINT32_MAX};
    const uint32_t rows[]={0,1,2,8,2048,UINT32_MAX};
    for(unsigned s=0;s<sizeof(shapes)/sizeof(*shapes);++s)
    for(unsigned t=0;t<sizeof(types)/sizeof(*types);++t)
    for(unsigned n=0;n<sizeof(rows)/sizeof(*rows);++n)
    for(unsigned p=0;p<2;++p)for(unsigned ordinary=0;ordinary<2;++ordinary)
    for(unsigned route=0;route<4;++route) {
        const lie_qwen_dense_request r={types[t],shapes[s][1],shapes[s][0],rows[n],p!=0,0};
        const bool expected=t==0&&rows[n]==1&&!p&&ordinary&&
            ((s==0&&(route==1||route==2))||((s==1||s==2)&&route==2));
        assert(lie_qwen_q8_generic_cu_eligible(&r,ordinary!=0,
            (lie_gpu_graph_body_route)route)==expected);++policy_cases;
        bool selected=true;
        assert(lie_hip_qwen_q8_generic_cu_try(weights,input,output,&r,
            ordinary!=0,NULL,&selected)==0&&!selected);
    }
    assert(!lie_qwen_q8_generic_cu_eligible(NULL,true,LIE_GPU_GRAPH_BODY_CAPTURE));
}
static void observer(void) {
    const char *roles[]={"indexer.k","indexer.q","shared.down","unrelated"};
    const uint32_t shapes[][2]={{128,2560},{512,2560},{2560,640},{2560,6144}};
    for(unsigned role=0;role<4;++role)for(unsigned s=0;s<4;++s)
    for(unsigned phase=0;phase<2;++phase)for(unsigned source=0;source<2;++source)
    for(unsigned device=0;device<2;++device)for(unsigned bad_rows=0;bad_rows<2;++bad_rows) {
        lie_qwen_matrix_observer o;lie_qwen_matrix_observer_init(&o,4096);
        uint16_t indices[2];
        const uint32_t st=source?LIE_GGUF_F16:LIE_GGUF_Q8_0;
        const uint32_t dt=device?LIE_GGUF_F16:LIE_GGUF_Q8_0;
        assert(lie_qwen_matrix_observer_bind(&o,roles[role],st,dt,
            shapes[s][1],shapes[s][0],indices,NULL)==LIE_OK);
        const lie_qwen_matrix_observer initial=o;
        lie_qwen_dense_request unadmitted={dt,shapes[s][1],shapes[s][0],1,false,4096};
        lie_qwen_matrix_observer_record(&o,indices[1],&unadmitted,LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE);
        assert(o.failed); /* A compatible shape is not admission. */
        o=initial;
        const bool can_bind=role<3&&s==role&&!source&&!device;
        assert(lie_qwen_matrix_observer_bind_generic_cu(&o,NULL)==
            (can_bind?LIE_OK:LIE_UNSUPPORTED));
        if(can_bind) {
            assert(o.plan.fingerprint!=initial.plan.fingerprint);
            const uint64_t fingerprint=o.plan.fingerprint;
            assert(lie_qwen_matrix_observer_bind_generic_cu(&o,NULL)==LIE_OK);
            assert(o.plan.fingerprint==fingerprint);
            assert(o.plan.entries[indices[0]].selected_variant==LIE_QWEN_POLICY_Q8);
            assert(o.plan.entries[indices[1]].selected_variant==LIE_QWEN_POLICY_Q8_GENERIC_CU);
        } else assert(!memcmp(&o,&initial,sizeof(o)));
        const lie_qwen_dense_request r={dt,shapes[s][1],shapes[s][0],bad_rows?2u:1u,phase==0,4096};
        lie_qwen_matrix_observer_record(&o,indices[phase],&r,LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE);
        const bool expected=role<3&&s==role&&phase==1&&!source&&!device&&!bad_rows;
        assert(o.failed!=expected);
        lie_kernel_plan_info snapshot;lie_kernel_plan_info_init(&snapshot);
        assert(lie_qwen_matrix_observer_snapshot(&o,&snapshot,NULL)==
            (expected?LIE_OK:LIE_BACKEND_FAILED));
        if(expected) {
            assert(snapshot.entries[indices[phase]].dispatch_count==1);
            const uint64_t fingerprint=o.plan.fingerprint;
            assert(lie_qwen_matrix_observer_bind_generic_cu(&o,NULL)==LIE_BACKEND_FAILED);
            assert(o.plan.fingerprint==fingerprint);
        }
        ++observer_cases;
    }
    assert(lie_qwen_matrix_observer_bind_generic_cu(NULL,NULL)==LIE_BACKEND_FAILED);
    lie_qwen_matrix_observer empty;lie_qwen_matrix_observer_init(&empty,4096);
    assert(lie_qwen_matrix_observer_bind_generic_cu(&empty,NULL)==LIE_UNSUPPORTED);
    empty.failed=true;
    assert(lie_qwen_matrix_observer_bind_generic_cu(&empty,NULL)==LIE_BACKEND_FAILED);
}
typedef struct {backend *b;bool prepare,expected_selected;int expected_status;} call;
static lie_status submit(void *raw,lie_error *e) {
    (void)e;call *c=raw;backend *b=c->b;++b->bodies;
    const lie_gpu_graph_body_route route=b->capturing?LIE_GPU_GRAPH_BODY_CAPTURE:LIE_GPU_GRAPH_BODY_EAGER;
    assert(lie_gpu_graphs_current_body_route(b->stream)==route);
    assert(lie_gpu_graphs_current_body_route((void *)(uintptr_t)0x98760000)==LIE_GPU_GRAPH_BODY_UNKNOWN);
    const lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,c->prepare?512u:128u,1,false,0};
    const unsigned before=residency_calls;bool selected=true;
    const int rc=lie_hip_qwen_q8_generic_cu_try(weights,input,output,&r,true,b->stream,&selected);
    assert(rc==c->expected_status&&selected==c->expected_selected);
    if(b->capturing)assert(residency_calls==before);
    return LIE_OK;
}
static lie_status empty(void *raw,lie_error *e) {
    (void)e;backend *b=raw;++b->bodies;
    assert(lie_gpu_graphs_current_body_route(b->stream)==
        (b->capturing?LIE_GPU_GRAPH_BODY_CAPTURE:LIE_GPU_GRAPH_BODY_EAGER));
    return LIE_OK;
}
static lie_status fail_body(void *raw,lie_error *e) {
    (void)e;backend *b=raw;
    assert(lie_gpu_graphs_current_body_route(b->stream)!=LIE_GPU_GRAPH_BODY_UNKNOWN);
    /* Same-owner reentry must not hide or replace the active observation. */
    assert(lie_gpu_graphs_run(b->owner,99,false,empty,b,false,NULL)==LIE_BACKEND_FAILED);
    assert(lie_gpu_graphs_current_body_route(b->stream)!=LIE_GPU_GRAPH_BODY_UNKNOWN);
    return LIE_BACKEND_FAILED;
}
static void *other_thread(void *raw) {
    backend *b=raw;assert(lie_gpu_graphs_current_body_route(b->stream)==LIE_GPU_GRAPH_BODY_UNKNOWN);
    return NULL;
}
static lie_status nested(void *raw,lie_error *e) {
    (void)e;backend *outer=raw,inner;
    assert(lie_gpu_graphs_current_body_route(outer->stream)==LIE_GPU_GRAPH_BODY_EAGER);
    pthread_t thread;assert(!pthread_create(&thread,NULL,other_thread,outer));
    assert(!pthread_join(thread,NULL));
    open_backend(&inner,(void *)(uintptr_t)0x67890000);
    assert(lie_gpu_graphs_run(inner.owner,1,false,empty,&inner,false,NULL)==LIE_OK);
    assert(lie_gpu_graphs_current_body_route(outer->stream)==LIE_GPU_GRAPH_BODY_EAGER);
    inner.fail_end=true;
    assert(lie_gpu_graphs_run(inner.owner,1,true,empty,&inner,false,NULL)==LIE_BACKEND_FAILED);
    assert(lie_gpu_graphs_current_body_route(outer->stream)==LIE_GPU_GRAPH_BODY_EAGER);
    assert(lie_gpu_graphs_close(&inner.owner,NULL)==LIE_OK);
    assert(lie_gpu_graphs_current_body_route(outer->stream)==LIE_GPU_GRAPH_BODY_EAGER);
    return LIE_OK;
}
int main(int argc,char **argv) {
    assert(argc==1||(argc==2&&!strcmp(argv[1],"failed-residency")));
    residency_error=argc==2?-3:0;policy();observer();
    const lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,128,1,false,0};
    bool selected=true;
    assert(lie_hip_qwen_q8_generic_cu_try(weights,input,output,&r,true,NULL,&selected)==0&&!selected);
    assert(!residency_calls&&!enqueue_calls);
    backend b;open_backend(&b,NULL);
    /* Warm the graph key with no module preparation, then directly capture:
     * no attribute query and no unprepared candidate submission are allowed. */
    assert(lie_gpu_graphs_run(b.owner,10,false,empty,&b,false,NULL)==LIE_OK);
    call c={&b,false,false,0};
    assert(lie_gpu_graphs_run(b.owner,10,true,submit,&c,false,NULL)==LIE_OK);
    assert(!residency_calls&&!enqueue_calls);
    c=(call){&b,true,false,residency_error};
    assert(lie_gpu_graphs_run(b.owner,11,false,submit,&c,false,NULL)==LIE_OK);
    assert(residency_calls==1&&!enqueue_calls);
    c=(call){&b,false,!residency_error,residency_error};
    assert(lie_gpu_graphs_run(b.owner,12,false,submit,&c,false,NULL)==LIE_OK);
    assert(lie_gpu_graphs_run(b.owner,12,true,submit,&c,false,NULL)==LIE_OK);
    const unsigned calls=enqueue_calls,bodies=b.bodies;
    assert(lie_gpu_graphs_run(b.owner,12,true,submit,&c,false,NULL)==LIE_OK);
    assert(enqueue_calls==calls&&b.bodies==bodies); /* Replay never calls body. */
    enqueue_error=-7;c.expected_status=residency_error?residency_error:-7;c.expected_selected=false;
    assert(lie_gpu_graphs_run(b.owner,13,false,submit,&c,false,NULL)==LIE_OK);
    assert(residency_calls==1);close_backend(&b);
    open_backend(&b,(void *)(uintptr_t)0x12340000);
    assert(lie_gpu_graphs_run(b.owner,1,false,nested,&b,false,NULL)==LIE_OK);
    close_backend(&b);
    open_backend(&b,NULL);
    assert(lie_gpu_graphs_run(b.owner,1,false,fail_body,&b,false,NULL)==LIE_BACKEND_FAILED);
    assert(lie_gpu_graphs_current_body_route(NULL)==LIE_GPU_GRAPH_BODY_UNKNOWN);
    close_backend(&b);
    open_backend(&b,NULL);
    assert(lie_gpu_graphs_run(b.owner,1,false,empty,&b,false,NULL)==LIE_OK);
    b.fail_end_open=true;
    assert(lie_gpu_graphs_run(b.owner,1,true,empty,&b,false,NULL)==LIE_BACKEND_FAILED);
    lie_gpu_graph_info info;
    assert(lie_gpu_graphs_inspect(b.owner,&info,NULL)==LIE_OK&&info.capture_open&&info.failed);
    assert(lie_gpu_graphs_current_body_route(NULL)==LIE_GPU_GRAPH_BODY_UNKNOWN);
    b.fail_end_open=false;close_backend(&b);
    printf("{\"passed\":true,\"GPU_used\":false,\"policy_cases\":%u,\"observer_cases\":%u,"
        "\"residency_queries\":%u,\"failed_residency\":%s,\"capture_queries\":0,"
        "\"nested_failure_restored\":true,\"thread_isolation\":true,\"replay_body_calls\":0}\n",
        policy_cases,observer_cases,residency_calls,residency_error?"true":"false");
    return 0;
}
