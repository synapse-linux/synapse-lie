/* SPDX-License-Identifier: MIT */
/* Real C17 sampling/completion control; DEVICE operators INERT. Readback
 * packets are explicit synthetic fixtures, never a CPU neural forward. */
#include "cuda_sampling_streams_internal.h"
#include "cuda_pointwise_internal.h"
#include "cuda_reduce_internal.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include "cuda_gather_internal.h"
#include "cuda_cat_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {uint32_t kind;void *dst;size_t bytes;cudaHostFn_t callback;void *context;} operation;
typedef struct {operation ops[8192];uint32_t issued,completed;} test_stream;
typedef struct {test_stream *stream;uint32_t target;} test_event;
struct lie_cuda_memory {test_stream stream;uint32_t pins;uint64_t held;};
typedef struct {const char *name;uint32_t rows,count;} trace_entry;
static trace_entry trace[512];static uint32_t traces;
static lie_cuda_sampling_streams *current;
static uint32_t device,hot,heaps,gpu_calls,fail_gpu,events,created_events,queries,drains,fail_drain,fail_sdk,guard_value,bad_id,suppressed;
static uintptr_t next_device=UINT64_C(1)<<44;
static lie_error error;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) {assert(!hot);++heaps;return __real_calloc(n,m);}
static void ok(lie_status r) {if(r!=LIE_OK)fprintf(stderr,"Sampling fixture: %u %s\n",r,error.message);assert(r==LIE_OK);}
static int rejected(void) {return ++gpu_calls==fail_gpu;}
static void record(const char *name,uint32_t rows,uint32_t count) {assert(traces<512);trace[traces++]=(trace_entry){name,rows,count};}
static void enqueue(test_stream *s,operation op) {assert(s->issued<8192);s->ops[s->issued++]=op;}
const char *cudaGetErrorString(cudaError_t r) {(void)r;return "inert original sampling failure";}
cudaError_t cudaGetDevice(int *out) {*out=(int)device;return cudaSuccess;}
cudaError_t cudaGetLastError(void) {return rejected()?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaDeviceGetAttribute(int *out,int kind,int d) {assert(!hot && (uint32_t)d==device);++queries;
    *out=kind==cudaDevAttrMultiProcessorCount?48:kind==cudaDevAttrMaxRegistersPerMultiprocessor?65536:kind==cudaDevAttrMaxBlocksPerMultiprocessor?32:2048;return cudaSuccess;}
lie_status lie_cuda_memory_pin(lie_cuda_memory *m,void **out,lie_error *e) {(void)e;assert(!hot);++m->pins;*out=&m->stream;return LIE_OK;}
lie_status lie_cuda_memory_unpin(lie_cuda_memory *m,lie_error *e) {(void)e;assert(!hot && m->pins);--m->pins;return LIE_OK;}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t bytes,void **out,lie_error *e) {(void)e;assert(!hot && bytes);*out=(void *)next_device;next_device=(next_device+bytes+255)&~(uintptr_t)255;m->held+=bytes;return LIE_OK;}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e) {(void)e;assert(!hot && b.data && b.bytes<=m->held && m->stream.completed==m->stream.issued);m->held-=b.bytes;return LIE_OK;}
cudaError_t cudaMallocHost(void **out,size_t bytes) {assert(!hot);*out=aligned_alloc(64,(bytes+63)&~(size_t)63);return *out?cudaSuccess:cudaErrorMemoryAllocation;}
cudaError_t cudaFreeHost(void *p) {assert(!hot);free(p);return cudaSuccess;}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {assert(!hot && flags==cudaEventDisableTiming);*out=calloc(1,sizeof(test_event));++events;++created_events;return cudaSuccess;}
cudaError_t cudaEventDestroy(cudaEvent_t p) {assert(events && !hot);--events;free(p);return cudaSuccess;}
cudaError_t cudaEventRecord(cudaEvent_t ev,cudaStream_t s) {if(rejected())return cudaErrorUnknown;test_event *e=ev;e->stream=s;e->target=((test_stream *)s)->issued;return cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t ev) {test_event *e=ev;return e->stream->completed>=e->target?cudaSuccess:cudaErrorNotReady;}
cudaError_t cudaLaunchHostFunc(cudaStream_t s,cudaHostFn_t f,void *arg) {if(rejected())return cudaErrorUnknown;enqueue(s,(operation){3,NULL,0,suppressed?NULL:f,arg});return cudaSuccess;}
static void packet(void *out,size_t bytes) {
    uint32_t s=current->groups.nucleus[current->status.nucleus_index],rows=current->groups.starts[s+1]-current->groups.starts[s],width=current->options.vocabulary;
    uint32_t cols=(uint32_t)(bytes/((size_t)rows*8)),count=(cols-2)/3;assert(cols==count*3+2 && (count==1024 || count==width));
    uint64_t *words=out;
    for(uint32_t row=0;row<rows;++row) {
        for(uint32_t col=0;col<count;++col) {
            uint64_t at=(uint64_t)row*cols+col;double value=col<width?-(double)col/1024.0:-INFINITY;
            int64_t id=col<width?(int64_t)col:-1,mass=col<width?1:0;
            memcpy(words+at,&value,8);memcpy(words+at+count,&id,8);memcpy(words+at+(uint64_t)count*2,&mass,8);
        }
        int64_t total=width;memcpy(words+(uint64_t)row*cols+(uint64_t)count*3,&total,8);memcpy(words+(uint64_t)row*cols+(uint64_t)count*3+1,&total,8);
    }
}
static void progress(test_stream *s,uint32_t through) {
    while(s->completed<through) {
        operation op=s->ops[s->completed++];
        if(op.kind==1)memcpy(op.dst,&guard_value,4);
        else if(op.kind==2)packet(op.dst,op.bytes);
        else if(op.kind==3 && op.callback)op.callback(op.context);
        else if(op.kind==4 || op.kind==5) {
            const lie_sampling_group *g=current->groups.group+current->status.group_index;
            uint32_t columns=g->candidates?g->candidates:1;
            assert(op.bytes==(uint64_t)g->rows*columns*(op.kind==4?8:4));
            for(uint32_t row=0;row<g->rows;++row)for(uint32_t col=0;col<columns;++col) {
                uint64_t at=(uint64_t)row*columns+col;
                if(op.kind==4)((int64_t *)op.dst)[at]=bad_id?-1:(int64_t)current->options.vocabulary-1-col;
                else ((float *)op.dst)[at]=2.0f-(float)(col/3)*.125f;
            }
        }
    }
}
cudaError_t cudaStreamSynchronize(cudaStream_t queue) {++drains;if(fail_drain)return cudaErrorUnknown;test_stream *s=queue;progress(s,s->issued);return cudaSuccess;}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t queue) {
    if(rejected())return cudaErrorUnknown;
    assert(current && queue==current->stream);
    if(kind==cudaMemcpyDeviceToHost) {
        uint32_t op;
        if(dst==lie_ss_host(current,LIE_SS_HSTATUS,4).data){assert(bytes==4);op=1;}
        else if(dst==lie_ss_host(current,LIE_SS_HPACKET,bytes).data){op=2;record("packet",0,0);}
        else if(dst==lie_ss_host(current,LIE_SS_HIDS,bytes).data){op=4;record("ids",current->groups.group[current->status.group_index].rows,current->groups.group[current->status.group_index].candidates);}
        else {assert(dst==lie_ss_host(current,LIE_SS_HVALUES,bytes).data);op=5;record("values",current->groups.group[current->status.group_index].rows,current->groups.group[current->status.group_index].candidates);}
        enqueue(queue,(operation){op,dst,bytes,NULL,NULL});
    } else {assert(kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToDevice);assert(src && dst && bytes);}
    return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void *p,int value,size_t bytes,cudaStream_t queue) {assert(p && value==0 && bytes && queue==current->stream);return rejected()?cudaErrorUnknown:cudaSuccess;}
static lie_status launched(void) {return rejected()?LIE_BACKEND_FAILED:LIE_OK;}
lie_status lie_cuda_pointwise_launch(const lie_cuda_pointwise_args *a,const lie_cuda_pointwise_sizes *z,lie_error *e) {(void)e;assert(a->stream==current->stream);
    if(a->op==LIE_POINT_BF16_F32)record(current->status.nucleus_index<current->groups.nucleus_count?"nucleus":"cast",a->rows,a->columns);
    if(a->op==LIE_POINT_FILL_I64 && current->options.vocabulary==1 && a->columns==1 && current->status.nucleus_index>=current->groups.nucleus_count)record("argmax",a->rows,0);
    assert(z->op==a->op);return launched();}
lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==current->stream);if(a->op==LIE_CUDA_REDUCE_ARGMAX_BF16)record("argmax",a->rows,0);return launched();}
lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,const lie_cuda_topk_step *s,lie_error *e) {(void)e;assert(a->stream==current->stream);
    if(s->scalar_bytes==4 && (!z->multiblock || s->op==LIE_TOPK_GATHER))record("topk",a->rows,a->k);
    return launched();}
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,const lie_cuda_sort_step *s,lie_error *e) {(void)z;(void)s;(void)e;assert(a->stream==current->stream);return launched();}
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,lie_error *e) {(void)z;(void)e;assert(a->stream==current->stream);return launched();}
lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b,lie_error *e) {(void)b;(void)e;assert(a->stream==current->stream);if(a->scalar_bytes==2)record("cat",z->rows,z->columns);return launched();}
lie_status lie_cuda_topk_scan_prepare(const lie_cuda_topk_sizes *z,void *s,lie_cuda_topk_scan_plan *out,lie_error *e) {(void)s;(void)e;assert(!hot);++queries;
    *out=z->multiblock?(lie_cuda_topk_scan_plan){1,sizeof(*out),300400,z->num_blocks,z->blocks_per_slice,4096}:(lie_cuda_topk_scan_plan){0};return LIE_OK;}
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *p,lie_error *e) {(void)e;assert(p->cub_version==300400);return fail_sdk?LIE_INVALID:LIE_OK;}
lie_status lie_cuda_sort_prepare(uint32_t rows,uint32_t cols,uint32_t scalar,uint32_t desc,uint32_t mode,void *queue,lie_cuda_sort_sdk_plan *out,lie_error *e) {(void)queue;(void)e;assert(!hot);++queries;
    *out=(lie_cuda_sort_sdk_plan){1,sizeof(*out),300400,rows,cols,scalar,desc,mode,!mode && cols>1 && cols<=128?64:0,mode?4096:0,mode && rows>1 && rows<128 && cols<1000000?4096:0};return LIE_OK;}
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {(void)e;assert(p->cub_version==300400);return fail_sdk?LIE_INVALID:LIE_OK;}
static lie_cuda_sampling_streams *create(lie_cuda_memory *m,lie_cuda_completion *completion,uint32_t width) {
    lie_draft_sampling smp[4]={{{3,.7,.95,0},0,1},{{11,0,1,0},0,1},{{5,.9,.8,4},.02,1},{{7,1,1,UINT32_MAX},0,1}};
    lie_cuda_sampling_streams_options o={1,sizeof(o),4,3,12,width,smp,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_sampling_streams *p=NULL;ok(lie_cuda_sampling_streams_create(m,completion,&o,&p,&error));return p;
}
static void run(uint32_t width,int report) {
    lie_cuda_memory memory={0};lie_wake_options wake={2,4096};lie_cuda_completion *completion=NULL;
    ok(lie_cuda_completion_create(&memory.stream,&wake,&completion,&error));uint32_t event_before=created_events;
    lie_cuda_sampling_streams *p=create(&memory,completion,width);current=p;assert(event_before==created_events && memory.pins==1);
    for(uint32_t pass=0;pass<4;++pass) {
        uint32_t slots[]={2,1,0,3};int32_t starts[]={0,2,3,6,7};uint64_t positions[7];
        for(uint32_t i=0;i<7;++i)positions[i]=pass==3?1048570+i:8192+i*7;
        if(pass==1){slots[0]=1;slots[1]=2;starts[3]=5;starts[4]=6;}
        if(pass==2){starts[1]=0;starts[2]=1;starts[3]=2;starts[4]=3;}
        if(pass==3){slots[0]=2;starts[1]=1;}
        lie_cuda_sampling_streams_args a={.abi_version=1,.struct_bytes=sizeof(a),.streams=pass==3?1:4,.source_rows=pass==3?1:(uint32_t)starts[4],.single=pass==3,
            .logits={(void *)(UINT64_C(1)<<42),(uint64_t)(pass==3?1:starts[4])*width*2},.guard={(void *)(UINT64_C(1)<<41),4},.starts=starts,.slots=slots,.positions=positions};
        lie_cuda_sampling_streams_ticket ticket;uint32_t before=heaps,query_before=queries,drain_before=drains;
        traces=0;gpu_calls=0;hot=1;ok(lie_cuda_sampling_streams_begin(p,&a,&ticket,&error));
        uint32_t ready=7;ok(lie_cuda_sampling_streams_observe(p,ticket,&ready,&error));assert(!ready);
        int32_t out[7];for(uint32_t i=0;i<7;++i)out[i]=-77;
        assert(lie_cuda_sampling_streams_take(p,ticket,out,a.source_rows,&error)==LIE_INVALID && out[0]==-77);
        for(uint32_t i=0;i<64 && !ready;++i){progress(&memory.stream,memory.stream.issued);ok(lie_cuda_sampling_streams_observe(p,ticket,&ready,&error));}
        assert(ready);ok(lie_cuda_sampling_streams_take(p,ticket,out,a.source_rows,&error));
        assert(lie_cuda_sampling_streams_take(p,ticket,out,a.source_rows,&error)==LIE_INVALID);
        assert(heaps==before && queries==query_before && drains==drain_before && events==1);
        for(uint32_t i=0;i<a.source_rows;++i)assert(out[i]>=0 && (uint32_t)out[i]<width);
        hot=0;
        if(report) {
            printf("{\"width\":%u,\"single\":%u,\"streams\":%u,\"starts\":[",width,a.single,a.streams);
            for(uint32_t i=0;i<=a.streams;++i)printf("%s%d",i?",":"",starts[i]);
            printf("],\"slots\":[");
            for(uint32_t i=0;i<a.streams;++i)printf("%s%u",i?",":"",slots[i]);
            printf("],\"positions\":[");
            for(uint32_t i=0;i<a.source_rows;++i)printf("%s%llu",i?",":"",(unsigned long long)positions[i]);
            printf("],\"picks\":[");
            for(uint32_t i=0;i<a.source_rows;++i)printf("%s%d",i?",":"",out[i]);
            printf("],\"trace\":[");
            for(uint32_t i=0;i<traces;++i)printf("%s[\"%s\",%u,%u]",i?",":"",trace[i].name,trace[i].rows,trace[i].count);
            puts("]}");
        }
        memory.stream.issued=memory.stream.completed=0;
    }
    ok(lie_cuda_sampling_streams_close(&p,&error));current=NULL;assert(!memory.pins && !memory.held);ok(lie_cuda_completion_close(&completion,&error));assert(!events);
}
static void failures(void) {
    for(uint32_t boundary=0;boundary<7;++boundary) {
        lie_cuda_memory memory={0};lie_wake_options wake={2,4096};lie_cuda_completion *completion=NULL;ok(lie_cuda_completion_create(&memory.stream,&wake,&completion,&error));
        lie_cuda_sampling_streams *p=create(&memory,completion,5001);current=p;
        uint32_t slots[]={2,1};int32_t starts[]={0,1,2};uint64_t positions[]={8192,8193};
        lie_cuda_sampling_streams_args a={.abi_version=1,.struct_bytes=sizeof(a),.streams=2,.source_rows=2,
            .logits={(void *)(UINT64_C(1)<<42),20004},.guard={(void *)(UINT64_C(1)<<41),4},.starts=starts,.slots=slots,.positions=positions};
        lie_cuda_sampling_streams_ticket ticket={0};gpu_calls=0;
        if(boundary<3)fail_gpu=boundary+1;
        if(boundary==3){fail_sdk=1;slots[0]=0;}
        if(boundary==4)guard_value=1;
        if(boundary==5)bad_id=1;
        if(boundary==6){slots[0]=99;}
        lie_status r=lie_cuda_sampling_streams_begin(p,&a,&ticket,&error);
        if(boundary==3 || boundary==6){assert(r==LIE_INVALID && !gpu_calls && !ticket.owner);ok(lie_cuda_sampling_streams_close(&p,&error));}
        else {
            if(r==LIE_OK) {uint32_t ready=0;for(uint32_t i=0;i<64 && r==LIE_OK && !ready;++i){progress(&memory.stream,memory.stream.issued);r=lie_cuda_sampling_streams_observe(p,ticket,&ready,&error);}}
            assert(r!=LIE_OK);assert(lie_cuda_sampling_streams_close(&p,&error)!=LIE_OK || !p);
            if(p){fail_drain=1;assert(lie_cuda_sampling_streams_abort(p,&error)==LIE_BACKEND_FAILED && p);fail_drain=0;ok(lie_cuda_sampling_streams_abort(p,&error));ok(lie_cuda_sampling_streams_close(&p,&error));}
        }
        fail_gpu=fail_sdk=guard_value=bad_id=0;current=NULL;ok(lie_cuda_completion_close(&completion,&error));assert(!events && !memory.pins && !memory.held);
    }
}
int main(int argc,char **argv) {
    int report=argc==2 && !strcmp(argv[1],"--traces");assert(argc==1 || report);
    const uint32_t widths[]={1,32,1030,5001,79591,248320};
    for(uint32_t i=0;i<6;++i)run(widths[i],report);
    failures();if(!report)puts("Original shared sampling: 24 changing/empty/single/group cohorts, real C17 producer/completion control and seven inert failure cases PASS (HOST ONLY; NO GPU MATH)");return 0;
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *s,lie_error *e) {return lie_cuda_topk_launch(a,z,s,e);}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *s,lie_error *e) {return lie_cuda_sort_launch(a,z,s,e);}
