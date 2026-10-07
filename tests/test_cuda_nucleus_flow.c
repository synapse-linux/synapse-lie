/* SPDX-License-Identifier: MIT */
/* Real C17 mass/shares/draw/completion controller; numerical endpoints are
 * INERT and D2H packets synthetic. NO CUDA math or neural CPU/GPU forward. */
#include "lie/cuda_nucleus_flow.h"
#include "nucleus_shares_fixture.h"
#include "cuda_pointwise_internal.h"
#include "cuda_reduce_internal.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include "cuda_gather_internal.h"
#include "cuda_cat_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {uint32_t kind;void *dst;size_t bytes;cudaHostFn_t callback;void *context;} operation;
typedef struct {operation ops[8192];uint32_t issued,completed;} test_stream;
typedef struct {test_stream *stream;uint32_t target;} test_event;
static lie_cuda_nucleus_flow_options current;
static uint32_t device,hot,heap_calls,gpu_calls,fail_gpu,event_count,created_events,drains,fail_drain,fail_query,fail_sdk;
static uint32_t guard_value,corrupt_packet,tied_last_row,suppressed,mass_calls,packet_reads;
static int64_t host_width;
static uint32_t host_status;
static uint64_t positions[3];
static lie_error error;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) {assert(!hot);++heap_calls;return __real_calloc(n,m);}
static uint64_t bits(double d) {uint64_t n;memcpy(&n,&d,8);return n;}
static int rejected(void) {return ++gpu_calls==fail_gpu;}
static lie_status launched(void) {return rejected()?LIE_BACKEND_FAILED:LIE_OK;}
const char *cudaGetErrorString(cudaError_t status) {(void)status;return "inert nucleus runtime failure";}
cudaError_t cudaGetDevice(int *out) {*out=(int)device;return cudaSuccess;}
cudaError_t cudaGetLastError(void) {return rejected()?cudaErrorUnknown:cudaSuccess;}
static void enqueue(test_stream *s,operation op) {assert(s->issued<8192);s->ops[s->issued++]=op;}
static void packet(void *dst,size_t bytes) {
    uint32_t rows=current.mass.rows,width=current.mass.columns;
    assert(bytes%((size_t)rows*8)==0);uint32_t columns=(uint32_t)(bytes/(rows*8));
    assert(columns>=5 && (columns-2)%3==0);uint32_t count=(columns-2)/3;
    assert(count==1024 || count==width);uint64_t *words=dst;
    for(uint32_t row=0;row<rows;++row) {
        for(uint32_t col=0;col<count;++col) {
            uint64_t at=(uint64_t)row*columns+col;
            double value=col<width?(tied_last_row && row+1==rows?0.0:-(double)col/1024.0):-INFINITY;
            if(corrupt_packet && !row && !col)value=NAN;
            words[at]=bits(value);int64_t id=col<width?(int64_t)col:-1,mass=col<width?1:0;
            memcpy(words+at+count,&id,8);memcpy(words+at+(uint64_t)count*2,&mass,8);
        }
        int64_t total=width;memcpy(words+(uint64_t)row*columns+(uint64_t)count*3,&total,8);
        memcpy(words+(uint64_t)row*columns+(uint64_t)count*3+1,&total,8);
    }
    ++packet_reads;
}
static void progress(test_stream *s,uint32_t through) {
    assert(through<=s->issued);
    while(s->completed<through) {
        operation op=s->ops[s->completed++];
        if(op.kind==1)memcpy(op.dst,&guard_value,4);
        else if(op.kind==2)packet(op.dst,op.bytes);
        else if(op.kind==3 && op.callback)op.callback(op.context);
    }
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t n,int kind,cudaStream_t queue) {
    if(rejected())return cudaErrorUnknown;
    assert(queue==current.mass.stream);
    if(kind==cudaMemcpyDeviceToHost) {
        if(n==4){assert(dst==current.host_status.data && src==current.mass.guard.data);enqueue(queue,(operation){1,dst,n,NULL,NULL});}
        else {assert(dst==current.shortlist.host_packet.data || dst==current.whole_shard.host_packet.data);enqueue(queue,(operation){2,dst,n,NULL,NULL});}
    } else assert(kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToDevice);
    return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void *p,int v,size_t n,cudaStream_t s) {(void)p;(void)n;assert(v==0 && s==current.mass.stream);return rejected()?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *out,unsigned flags) {assert(flags==cudaStreamNonBlocking);*out=calloc(1,sizeof(test_stream));return *out?cudaSuccess:cudaErrorMemoryAllocation;}
cudaError_t cudaStreamDestroy(cudaStream_t p) {free(p);return cudaSuccess;}
cudaError_t cudaStreamSynchronize(cudaStream_t p) {++drains;if(fail_drain)return cudaErrorUnknown;test_stream *s=p;progress(s,s->issued);return cudaSuccess;}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {assert(flags==cudaEventDisableTiming);*out=calloc(1,sizeof(test_event));++event_count;++created_events;return cudaSuccess;}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {if(rejected())return cudaErrorUnknown;test_event *e=event;e->stream=stream;e->target=((test_stream *)stream)->issued;return cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t event) {test_event *e=event;if(fail_query)return cudaErrorUnknown;return e->stream->completed>=e->target?cudaSuccess:cudaErrorNotReady;}
cudaError_t cudaEventDestroy(cudaEvent_t p) {free(p);assert(event_count);--event_count;return cudaSuccess;}
cudaError_t cudaLaunchHostFunc(cudaStream_t stream,cudaHostFn_t fn,void *arg) {if(rejected())return cudaErrorUnknown;enqueue(stream,(operation){3,NULL,0,suppressed?NULL:fn,arg});return cudaSuccess;}
lie_status lie_cuda_pointwise_launch(const lie_cuda_pointwise_args *a,const lie_cuda_pointwise_sizes *z,lie_error *e) {
    (void)z;(void)e;if(a->op==LIE_POINT_BF16_F32 && a->input.data==current.mass.logits.data)++mass_calls;
    assert(a->stream==current.mass.stream);return launched();
}
lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==current.mass.stream);return launched();}
lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,const lie_cuda_topk_step *s,lie_error *e) {(void)z;(void)s;(void)e;assert(a->stream==current.mass.stream);return launched();}
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,const lie_cuda_sort_step *s,lie_error *e) {(void)z;(void)s;(void)e;assert(a->stream==current.mass.stream);return launched();}
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==current.mass.stream);return launched();}
lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b,lie_error *e) {(void)z;(void)b;(void)e;assert(a->stream==current.mass.stream);return launched();}
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *p,lie_error *e) {(void)p;(void)e;return LIE_OK;}
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {(void)e;return fail_sdk && p->columns==current.mass.columns?LIE_INVALID:LIE_OK;}
static void ok(lie_status s) {if(s!=LIE_OK)fprintf(stderr,"%s\n",error.message);assert(s==LIE_OK);}
static lie_cuda_nucleus_flow_status snapshot(lie_cuda_nucleus_flow *p) {lie_cuda_nucleus_flow_status s;ok(lie_cuda_nucleus_flow_snapshot(p,&s,&error));return s;}
static void prepare(uint32_t rows,uint32_t width,cudaStream_t stream,lie_cuda_completion *completion) {
    current=(lie_cuda_nucleus_flow_options){.abi_version=1,.struct_bytes=sizeof(current),.physical_vocabulary=width,
        .metadata_budget_bytes=4*1024*1024,.completion=completion,.host_status={&host_status,4}};
    current.shortlist=lie_nucleus_shares_fixture(rows,width,1024,0,&host_width);
    current.whole_shard=lie_nucleus_shares_fixture(rows,width,width,0,&host_width);
    lie_cuda_nucleus_mass_args *m=&current.mass;
    *m=(lie_cuda_nucleus_mass_args){.abi_version=1,.struct_bytes=sizeof(*m),.rows=rows,.columns=width,.temperature=0.7,
        .device={48,2048},.stream=stream,.scaled=current.shortlist.ordered.selection.input,
        .mass=current.shortlist.mass,.guard=current.shortlist.ordered.selection.guard};
    lie_cuda_reduce_sizes r,w;ok(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,width,&m->device,&r,&error));
    ok(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,1,&m->device,&w,&error));uint64_t n=(uint64_t)rows*width;
    lie_cuda_span *roles[]={&m->logits,&m->cast_f32,&m->lane_a,&m->lane_b,&m->row_top,&m->top,&m->indices,&m->scratch};
    uint64_t sizes[]={n*2,n*4,n*8,n*8,(uint64_t)rows*8,(uint64_t)rows*8,(uint64_t)rows*8,r.scratch_bytes>w.scratch_bytes?r.scratch_bytes:w.scratch_bytes};
    for(uint32_t i=0;i<8;++i)*roles[i]=lie_nucleus_fixture_loan(40+i,sizes[i]);
    uint64_t count=width>1024?width:1024;
    void *packet_storage=calloc((size_t)rows*(size_t)(count*3+2),8),*value_storage=rows>1?calloc((size_t)rows*(size_t)count,8):NULL;
    assert(packet_storage && (rows==1 || value_storage));
    lie_cuda_nucleus_shares_args *frames[]={&current.shortlist,&current.whole_shard};
    for(uint32_t i=0;i<2;++i) {
        frames[i]->ordered.selection.stream=frames[i]->ordered.sort.stream=stream;
        frames[i]->host_packet=(lie_cuda_span){packet_storage,(uint64_t)rows*(count*3+2)*8};
        frames[i]->host_values=rows>1?(lie_cuda_span){value_storage,(uint64_t)rows*count*8}:(lie_cuda_span){0};
    }
    gpu_calls=fail_gpu=drains=fail_drain=fail_query=fail_sdk=guard_value=corrupt_packet=tied_last_row=suppressed=mass_calls=packet_reads=0;
    for(uint32_t row=0;row<rows;++row)positions[row]=8192+(uint64_t)row*7;
}
static void free_storage(void) {free(current.shortlist.host_packet.data);free(current.shortlist.host_values.data);}
static lie_cuda_nucleus_flow *create(void) {lie_cuda_nucleus_flow *p=NULL;ok(lie_cuda_nucleus_flow_create(&current,&p,&error));return p;}
static lie_status finish(lie_cuda_nucleus_flow *p,lie_cuda_nucleus_flow_ticket ticket) {
    uint32_t done=0;
    for(uint32_t steps=0;steps<8 && !done;++steps) {
        test_stream *s=current.mass.stream;progress(s,s->issued);
        lie_status r=lie_cuda_nucleus_flow_observe(p,ticket,&done,&error);if(r!=LIE_OK)return r;
    }
    assert(done);return LIE_OK;
}
static void *peer(void *arg) {lie_cuda_nucleus_flow *p=arg;lie_cuda_nucleus_flow_status s;
    assert(lie_cuda_nucleus_flow_snapshot(p,&s,NULL)==LIE_WRONG_OWNER && lie_cuda_nucleus_flow_close(&p,NULL)==LIE_WRONG_OWNER);return NULL;}
static void run_case(uint32_t rows,uint32_t width,uint32_t scenario,double min_p,uint64_t seed,int report) {
    cudaStream_t stream;assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    lie_wake_options wake={2,4096};lie_cuda_completion *completion=NULL;ok(lie_cuda_completion_create(stream,&wake,&completion,&error));
    uint32_t events_before=created_events;prepare(rows,width,stream,completion);tied_last_row=scenario==3;
    lie_cuda_nucleus_flow *p=create();assert(created_events==events_before);
    const double thresholds[]={0.05,1.0,0.999,0.1};lie_sampling sampling={.seed=seed,.temperature=0.7,.top_p=thresholds[scenario]};
    lie_cuda_nucleus_flow_ticket ticket;uint32_t heaps=heap_calls;hot=1;
    ok(lie_cuda_nucleus_flow_begin(p,positions,&sampling,min_p,&ticket,&error));
    uint32_t ready=9;ok(lie_cuda_nucleus_flow_observe(p,ticket,&ready,&error));assert(!ready && !packet_reads);
    assert(snapshot(p).phase==LIE_NUCLEUS_FLOW_SHARD);
    ok(finish(p,ticket));lie_cuda_nucleus_flow_status status=snapshot(p);
    assert(status.phase==LIE_NUCLEUS_FLOW_READY && mass_calls==1 && status.frontiers==2*(1+status.retries) &&
        packet_reads==1+status.retries && !drains && created_events==events_before && heaps==heap_calls);
    uint32_t calls=gpu_calls;ok(lie_cuda_nucleus_flow_observe(p,ticket,&ready,&error));assert(ready && calls==gpu_calls);
    lie_nucleus_pick picks[3];memset(picks,0xa5,sizeof(picks));ok(lie_cuda_nucleus_flow_take(p,ticket,picks,rows,&error));
    assert(lie_cuda_nucleus_flow_take(p,ticket,picks,rows,&error)==LIE_INVALID);
    hot=0;
    if(report) {
        printf("{\"rows\":%u,\"width\":%u,\"scenario\":%u,\"min_p\":%.17g,\"seed\":%llu,\"retries\":%u,\"frontiers\":%llu,\"mass_calls\":%u,\"picks\":[",
            rows,width,scenario,min_p,(unsigned long long)seed,status.retries,(unsigned long long)status.frontiers,mass_calls);
        for(uint32_t row=0;row<rows;++row)printf("%s[%d,%llu]",row?",":"",picks[row].token,(unsigned long long)bits(picks[row].probability));
        puts("]}");
    }
    ok(lie_cuda_nucleus_flow_close(&p,&error));ok(lie_cuda_completion_close(&completion,&error));
    assert(cudaStreamDestroy(stream)==cudaSuccess);free_storage();assert(!event_count);
}
static void lifecycle_faults(void) {
    cudaStream_t stream;assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    lie_wake_options wake={2,4096};lie_cuda_completion *c=NULL;ok(lie_cuda_completion_create(stream,&wake,&c,&error));
    prepare(2,5001,stream,c);lie_sampling sampling={.seed=3,.temperature=0.7,.top_p=1.0};
    lie_cuda_nucleus_flow *p=create();lie_cuda_nucleus_flow_ticket t;ok(lie_cuda_nucleus_flow_begin(p,positions,&sampling,0.0,&t,&error));
    ok(finish(p,t));uint32_t endpoints=gpu_calls;ok(lie_cuda_nucleus_flow_close(&p,&error));
    for(uint32_t f=1;f<=endpoints;++f) {
        gpu_calls=mass_calls=packet_reads=0;fail_gpu=f;p=create();
        lie_status r=lie_cuda_nucleus_flow_begin(p,positions,&sampling,0.0,&t,&error);
        if(r==LIE_OK)r=finish(p,t);
        assert(r==LIE_BACKEND_FAILED);
        assert(snapshot(p).phase==LIE_NUCLEUS_FLOW_FAILED);
        if(snapshot(p).needs_drain)assert(lie_cuda_nucleus_flow_close(&p,&error)==LIE_INVALID && p);
        fail_gpu=0;ok(lie_cuda_nucleus_flow_abort(p,&error));ok(lie_cuda_nucleus_flow_close(&p,&error));
        lie_cuda_completion_state bridge;ok(lie_cuda_completion_snapshot(c,&bridge,&error));
        if(bridge.phase==LIE_CUDA_COMPLETION_FAILED) {
            ok(lie_cuda_completion_close(&c,&error));ok(lie_cuda_completion_create(stream,&wake,&c,&error));current.completion=c;
        }
    }
    /* Fail admission's whole-shard SDK before the first mass submission. */
    fail_sdk=1;gpu_calls=0;p=NULL;assert(lie_cuda_nucleus_flow_create(&current,&p,&error)==LIE_INVALID && !p && !gpu_calls);
    fail_sdk=0;p=create();fail_sdk=1;gpu_calls=0;
    assert(lie_cuda_nucleus_flow_begin(p,positions,&sampling,0.0,&t,&error)==LIE_INVALID && !gpu_calls);
    fail_sdk=0;ok(lie_cuda_nucleus_flow_close(&p,&error));
    /* Actual event readiness, never a watchdog tick, permits packet launch. */
    p=create();suppressed=1;ok(lie_cuda_nucleus_flow_begin(p,positions,&sampling,0.0,&t,&error));
    struct pollfd timer={lie_cuda_nucleus_flow_fd(p,LIE_WAKE_WATCHDOG),POLLIN,0};assert(poll(&timer,1,100)>0);
    uint32_t ready=1;uint32_t before=gpu_calls;ok(lie_cuda_nucleus_flow_observe(p,t,&ready,&error));
    assert(!ready && gpu_calls==before && snapshot(p).phase==LIE_NUCLEUS_FLOW_SHARD);
    assert(lie_cuda_nucleus_flow_close(&p,&error)==LIE_INVALID && p);
    fail_drain=1;assert(lie_cuda_nucleus_flow_abort(p,&error)==LIE_BACKEND_FAILED && p && snapshot(p).needs_drain);
    fail_drain=0;ok(lie_cuda_nucleus_flow_abort(p,&error));ok(lie_cuda_nucleus_flow_close(&p,&error));suppressed=0;
    for(uint32_t mode=0;mode<3;++mode) {
        p=create();guard_value=mode==0?7:0;corrupt_packet=mode==1;fail_query=mode==2;
        ok(lie_cuda_nucleus_flow_begin(p,positions,&sampling,0.0,&t,&error));
        assert(finish(p,t)==LIE_BACKEND_FAILED);assert(snapshot(p).phase==LIE_NUCLEUS_FLOW_FAILED);
        fail_query=0;ok(lie_cuda_nucleus_flow_abort(p,&error));ok(lie_cuda_nucleus_flow_close(&p,&error));guard_value=corrupt_packet=0;
        /* A query fault poisons this original bridge: recreate only after its
         * own checked close, not by resetting an in-flight generation. */
        if(mode==2) {ok(lie_cuda_completion_close(&c,&error));ok(lie_cuda_completion_create(stream,&wake,&c,&error));current.completion=c;}
    }
    p=create();pthread_t worker;assert(!pthread_create(&worker,NULL,peer,p) && !pthread_join(worker,NULL));
    device=1;lie_cuda_nucleus_flow_status s;assert(lie_cuda_nucleus_flow_snapshot(p,&s,&error)==LIE_WRONG_OWNER);device=0;
    ok(lie_cuda_nucleus_flow_close(&p,&error));ok(lie_cuda_completion_close(&c,&error));assert(cudaStreamDestroy(stream)==cudaSuccess);
    free_storage();assert(!event_count);printf("Checked %u runtime/numerical failure frontiers; original reused completion, watchdog/guard/drain/owner refusals PASS (HOST ONLY)\n",endpoints);
}
static void plan_refusals(void) {
    cudaStream_t stream;assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    lie_wake_options wake={2,4096};lie_cuda_completion *c=NULL;ok(lie_cuda_completion_create(stream,&wake,&c,&error));prepare(2,1030,stream,c);
    lie_cuda_nucleus_flow_sizes marker,z;memset(&marker,0xa5,sizeof(marker));lie_cuda_nucleus_flow_options o=current;
    o.whole_shard.packet.data=o.mass.scaled.data;z=marker;
    assert(lie_cuda_nucleus_flow_plan(&o,&z,&error)==LIE_INVALID && !memcmp(&z,&marker,sizeof(z)));
    o=current;o.host_status.data=o.mass.logits.data;z=marker;assert(lie_cuda_nucleus_flow_plan(&o,&z,&error)==LIE_INVALID && !memcmp(&z,&marker,sizeof(z)));
    o=current;o.whole_shard.count=1024;z=marker;assert(lie_cuda_nucleus_flow_plan(&o,&z,&error)==LIE_INVALID && !memcmp(&z,&marker,sizeof(z)));
    o=current;o.metadata_budget_bytes=1;z=marker;assert(lie_cuda_nucleus_flow_plan(&o,&z,&error)==LIE_RESOURCE_LIMIT && !memcmp(&z,&marker,sizeof(z)));
    /* Exact dead GPU mass lane reuse retains original ordered lifetime. */
    o=current;o.shortlist.ordered.selection.values=o.mass.lane_b;o.shortlist.ordered.sort.values=o.mass.lane_b;
    ok(lie_cuda_nucleus_flow_plan(&o,&z,&error));
    lie_cuda_nucleus_flow *p=create();lie_sampling smp={3,0.7,0.5,0};lie_cuda_nucleus_flow_ticket ticket;
    uint32_t before=gpu_calls;
    assert(lie_cuda_nucleus_flow_begin(p,positions,&smp,0.0,(lie_cuda_nucleus_flow_ticket *)current.shortlist.host_packet.data,&error)==LIE_INVALID && gpu_calls==before);
    ok(lie_cuda_nucleus_flow_begin(p,positions,&smp,0.0,&ticket,&error));
    uint32_t ready=9;lie_cuda_nucleus_flow_ticket stale=ticket;--stale.generation;
    assert(lie_cuda_nucleus_flow_observe(p,stale,&ready,&error)==LIE_INVALID && ready==9);
    assert(lie_cuda_nucleus_flow_observe(p,ticket,current.host_status.data,&error)==LIE_INVALID);
    ok(finish(p,ticket));lie_nucleus_pick out[3];memset(out,0xa5,sizeof(out));
    assert(lie_cuda_nucleus_flow_take(p,ticket,out,1,&error)==LIE_INVALID && out[0].token==(int32_t)UINT32_C(0xa5a5a5a5));
    assert(lie_cuda_nucleus_flow_take(p,ticket,(lie_nucleus_pick *)current.shortlist.host_packet.data,2,&error)==LIE_INVALID);
    ok(lie_cuda_nucleus_flow_take(p,ticket,out,2,&error));ok(lie_cuda_nucleus_flow_close(&p,&error));
    ok(lie_cuda_completion_close(&c,&error));assert(cudaStreamDestroy(stream)==cudaSuccess);free_storage();
}
int main(int argc,char **argv) {
    int report=argc==2 && !strcmp(argv[1],"--flow-json");assert(argc==1 || report);
    const uint32_t widths[]={8,1030,5001};const uint64_t seeds[]={3,17,UINT64_MAX};
    for(uint32_t rows=1;rows<=3;++rows)for(uint32_t w=0;w<3;++w)for(uint32_t scenario=0;scenario<4;++scenario)
    for(uint32_t m=0;m<2;++m)for(uint32_t seed=0;seed<3;++seed)run_case(rows,widths[w],scenario,m?0.9:0.0,seeds[seed],report);
    if(!report){lifecycle_faults();plan_refusals();puts("Original mass/shares/draw/whole-stream retry through reused reactive completion PASS (HOST ONLY; NO CUDA NUMERICS)");}
    return 0;
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *s,lie_error *e) {return lie_cuda_topk_launch(a,z,s,e);}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *s,lie_error *e) {return lie_cuda_sort_launch(a,z,s,e);}
