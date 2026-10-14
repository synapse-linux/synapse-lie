/* SPDX-License-Identifier: MIT */
/* Actual C17 composition with inert device endpoints. No CUDA arithmetic,
 * neural CPU forward, model acceptance or performance qualification. */
#include "lie/cuda_topk_order.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include "cuda_gather_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
typedef struct {uint32_t family,op,row;uint64_t bytes;void *dst;const void *src;} operation;
static operation trace[256];
static lie_cuda_topk_order_args expected;
static lie_cuda_topk_order_sizes sizes;
static uint32_t calls,fail_call,scan_checks,sort_checks,fail_scan,fail_sort;
static uint32_t show_flows;
static int record(operation op) {
    assert(calls<256);trace[calls++]=op;return calls==fail_call;
}
const char *cudaGetErrorString(cudaError_t error) {(void)error;return "inert original submission failure";}
cudaError_t cudaMemsetAsync(void *p,int value,size_t bytes,cudaStream_t stream) {
    assert(value==0 && stream==expected.selection.stream);
    return record((operation){.family=2,.bytes=bytes,.dst=p})?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyDeviceToDevice && stream==expected.selection.stream);
    return record((operation){.family=5,.bytes=bytes,.dst=dst,.src=src})?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaGetLastError(void) {
    return record((operation){.family=6})?cudaErrorUnknown:cudaSuccess;
}
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *p,lie_error *e) {
    (void)e;++scan_checks;assert(!memcmp(p,&expected.selection.scan,sizeof(*p)));
    return fail_scan?LIE_INVALID:LIE_OK;
}
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {
    (void)e;++sort_checks;assert(!memcmp(p,&expected.sort.sdk,sizeof(*p)));
    return fail_sort?LIE_INVALID:LIE_OK;
}
lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *step,lie_error *e) {
    (void)e;assert(!memcmp(a,&expected.selection,sizeof(*a)) && !memcmp(z,&sizes.selection,sizeof(*z)));
    assert(step->scalar_bytes==expected.scalar_bytes && step->op!=LIE_TOPK_SORT);
    return record((operation){.family=1,.op=step->op})?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *step,lie_error *e) {
    (void)e;assert(!memcmp(a,&expected.sort,sizeof(*a)) && !memcmp(z,&sizes.sort,sizeof(*z)));
    return record((operation){.family=3,.op=step->op,.row=step->row})?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,lie_error *e) {
    (void)e;const lie_cuda_gather_sizes *g=&sizes.gather;
    assert(z->rows==g->rows && z->source_columns==g->source_columns && z->columns==g->columns &&
        z->dimensions==g->dimensions && z->block_threads==g->block_threads && z->thread_work==g->thread_work &&
        z->grid_x==g->grid_x && z->elements==g->elements && z->input_bytes==g->input_bytes &&
        z->index_bytes==g->index_bytes && z->output_bytes==g->output_bytes);
    for(uint32_t dim=0;dim<2;++dim) {
        assert(z->shape[dim]==g->shape[dim]);
        for(uint32_t arg=0;arg<3;++arg)assert(z->strides[arg][dim]==g->strides[arg][dim]);
    }
    assert(a->rows==expected.selection.rows && a->source_columns==expected.selection.k && a->columns==expected.selection.k);
    assert(a->input.data==expected.selection.indices.data && a->indices.data==expected.sort.indices.data &&
        a->output.data==expected.gathered_indices.data && a->guard.data==expected.selection.guard.data &&
        a->stream==expected.selection.stream);
    return record((operation){.family=4})?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_span loan(uint32_t slot,uint64_t bytes) {
    return bytes?(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(slot+1)),bytes}:(lie_cuda_span){0};
}
static lie_cuda_topk_order_args args(uint32_t rows,uint32_t columns,uint32_t k,uint32_t width,uint32_t largest) {
    lie_cuda_topk_order_args a={.abi_version=1,.struct_bytes=sizeof(a),.scalar_bytes=width};
    a.selection=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(a.selection),.rows=rows,.columns=columns,
        .k=k,.largest=largest,.device={48,65536,24},.stream=(void *)(uintptr_t)1};
    lie_cuda_topk_sizes t;lie_cuda_sort_sizes s;lie_error e={0};
    assert((width==4?lie_cuda_topk_plan(rows,columns,k,largest,&a.selection.device,&t,&e):
        lie_cuda_topk_f64_plan(rows,columns,k,largest,&a.selection.device,&t,&e))==LIE_OK);
    if(t.multiblock)a.selection.scan=(lie_cuda_topk_scan_plan){1,sizeof(a.selection.scan),300400,t.num_blocks,t.blocks_per_slice,4096};
    a.selection.input=loan(0,t.input_bytes);a.selection.values=loan(1,t.values_bytes);a.selection.indices=loan(2,t.indices_bytes);
    a.selection.scratch=loan(3,t.scratch_bytes);a.selection.scan_scratch=loan(4,a.selection.scan.bytes);a.selection.guard=loan(5,4);
    a.sort=(lie_cuda_sort_args){.abi_version=1,.struct_bytes=sizeof(a.sort),.rows=rows,.columns=k,
        .scalar_bytes=width,.descending=largest,.mode=k>4096,.stream=a.selection.stream,.guard=a.selection.guard};
    assert(lie_cuda_sort_plan(rows,k,width,largest,a.sort.mode,48,&s,&e)==LIE_OK);
    a.sort.sdk=(lie_cuda_sort_sdk_plan){1,sizeof(a.sort.sdk),300400,rows,k,width,largest,a.sort.mode,
        k>1 && k<=128?48:0,a.sort.mode?4096:0,s.kind==LIE_CUDA_SORT_FULL_SEGMENTS?8192:0};
    a.sort.input=a.sort.mode?a.selection.values:(lie_cuda_span){0};
    a.sort.values=a.sort.mode?loan(6,s.values_bytes):a.selection.values;
    a.sort.indices=a.sort.mode?loan(7,s.indices_bytes):a.selection.indices;
    a.sort.scratch=loan(8,s.scratch_bytes);a.sort.primary_scratch=loan(9,a.sort.sdk.primary_bytes);
    a.sort.segment_scratch=loan(10,a.sort.sdk.segment_bytes);
    a.gathered_indices=a.sort.mode?loan(11,t.indices_bytes):(lie_cuda_span){0};
    return a;
}
static void reset(void) {calls=fail_call=scan_checks=sort_checks=fail_scan=fail_sort=0;}
static void execute(lie_cuda_topk_order_args a) {
    lie_error e={0};expected=a;reset();
    assert(lie_cuda_topk_order_validate(&a,&sizes,&e)==LIE_OK);
    assert(lie_cuda_topk_order_enqueue(&a,&e)==LIE_OK && calls);
    uint32_t selection=1;
    if(sizes.selection.multiblock) {
        assert(trace[0].family==1 && trace[0].op==LIE_TOPK_FILL && trace[1].family==2 && trace[2].family==2);
        selection=3;
        for(uint32_t bit=0;bit<a.scalar_bytes;++bit) {
            assert(trace[selection++].op==LIE_TOPK_DIGIT_COUNTS);
            assert(trace[selection++].op==LIE_TOPK_CUMSUM);
            assert(trace[selection++].op==LIE_TOPK_WITHIN);
        }
        assert(trace[selection++].op==LIE_TOPK_KTH_COUNTS);
        assert(trace[selection++].op==LIE_TOPK_SCAN_WITHIN);
        assert(trace[selection++].op==LIE_TOPK_SCAN_KTH);
        assert(trace[selection++].op==LIE_TOPK_GATHER);
    } else assert(trace[0].family==1 && trace[0].op==LIE_TOPK_SINGLE);
    uint32_t count=calls;
    if(!a.sort.mode) {
        assert(calls==selection+(a.selection.k>1));
        if(a.selection.k>1)assert(trace[selection].family==3 && trace[selection].op==LIE_SORT_INPLACE);
    } else {
        uint32_t sorts=sizes.sort.kind==LIE_CUDA_SORT_LARGE_SEGMENTS?1+a.selection.rows:
            sizes.sort.kind==LIE_CUDA_SORT_FULL_SEGMENTS?4:2;
        assert(calls==selection+sorts+5);
        for(uint32_t i=selection;i<selection+sorts;++i)assert(trace[i].family==3);
        uint32_t g=selection+sorts;
        assert(trace[g].family==4 && trace[g+1].family==5 && trace[g+2].family==6 && trace[g+3].family==5 && trace[g+4].family==6);
        assert(trace[g+1].dst==a.selection.indices.data && trace[g+1].src==a.gathered_indices.data && trace[g+1].bytes==sizes.selection.indices_bytes);
        assert(trace[g+3].dst==a.selection.values.data && trace[g+3].src==a.sort.values.data && trace[g+3].bytes==sizes.selection.values_bytes);
    }
    if(show_flows) {
        printf("[%u,%u,%u,%u,%u,[1",a.selection.rows,a.selection.columns,a.selection.k,a.scalar_bytes,a.selection.largest);
        uint32_t sorted=0;
        for(uint32_t i=0;i<count;++i) {
            if(trace[i].family==3 && !sorted) {printf(",2");sorted=1;}
            else if(trace[i].family==4)printf(",3");
            else if(trace[i].family==5)printf(",%u",trace[i].dst==a.selection.indices.data?4:5);
        }
        puts("]]");return;
    }
    for(uint32_t i=1;i<=count;++i) {
        reset();fail_call=i;
        assert(lie_cuda_topk_order_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i);
    }
    if(sizes.selection.multiblock) {
        reset();fail_scan=1;
        assert(lie_cuda_topk_order_enqueue(&a,&e)==LIE_INVALID && !calls && scan_checks==1 && !sort_checks);
    }
    if(sizes.sort.kind!=LIE_CUDA_SORT_IDENTITY) {
        reset();fail_sort=1;
        assert(lie_cuda_topk_order_enqueue(&a,&e)==LIE_INVALID && !calls && sort_checks==1);
    }
}
static void refused(lie_cuda_topk_order_args a) {
    lie_error e={0};lie_cuda_topk_order_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_topk_order_sizes z=marker;reset();
    assert(lie_cuda_topk_order_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&z,&marker,sizeof(z)));
    assert(lie_cuda_topk_order_enqueue(&a,&e)==LIE_INVALID && !calls && !scan_checks && !sort_checks);
}
static void refusals(lie_cuda_topk_order_args a) {
    for(uint32_t i=0;i<7;++i) {
        lie_cuda_topk_order_args bad=a;
        uint32_t *fields[]={&bad.abi_version,&bad.struct_bytes,&bad.scalar_bytes,&bad.sort.rows,
            &bad.sort.columns,&bad.sort.scalar_bytes,&bad.sort.descending};
        ++*fields[i];refused(bad);
    }
    lie_cuda_topk_order_args bad=a;bad.sort.stream=(void *)(uintptr_t)2;refused(bad);
    bad=a;bad.sort.guard=loan(15,4);refused(bad);
    bad=a;++bad.sort.sdk.cub_version;refused(bad);
    bad=a;bad.sort.input=loan(15,bad.sort.input.bytes);refused(bad);
    /* Exhaust all cross-component consumed aliases while preserving the
     * intentional producer/consumer bindings and adequate loan capacities. */
    for(uint32_t i=0;i<12;++i)for(uint32_t j=i+1;j<12;++j) {
        bad=a;
        lie_cuda_span *spans[]={&bad.selection.input,&bad.selection.values,&bad.selection.indices,&bad.selection.scratch,
            &bad.selection.scan_scratch,&bad.selection.guard,&bad.sort.values,&bad.sort.indices,&bad.sort.scratch,
            &bad.sort.primary_scratch,&bad.sort.segment_scratch,&bad.gathered_indices};
        if(!spans[i]->bytes || !spans[j]->bytes)continue;
        spans[j]->data=spans[i]->data;
        bad.sort.input=bad.selection.values;bad.sort.guard=bad.selection.guard;refused(bad);
    }
    bad=a;--bad.gathered_indices.bytes;refused(bad);
    bad=a;bad.gathered_indices.data=(void *)((uintptr_t)bad.gathered_indices.data+1);refused(bad);
    bad=args(35,248320,1024,8,1);bad.gathered_indices=loan(15,8);refused(bad);
    bad=args(35,248320,1024,8,1);bad.sort.values=loan(15,bad.sort.values.bytes);refused(bad);
    bad=args(35,248320,1024,8,1);bad.sort.indices=loan(15,bad.sort.indices.bytes);refused(bad);
}
int main(int argc,char **argv) {
    show_flows=argc==2 && !strcmp(argv[1],"--flow-json");assert(argc==1 || show_flows);
    static const uint32_t k[]={1,2,32,33,128,129,1024,1025,2049,4096,4097,79591,248320};
    static const uint32_t rows[]={1,2,35,127,128};
    for(uint32_t width=4;width<=8;width+=4)
    for(uint32_t largest=0;largest<=1;++largest)
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(k)/sizeof(k[0]);++c)execute(args(rows[r],248320,k[c],width,largest));
    execute(args(1,1,1,4,1));execute(args(35,128,32,8,1));execute(args(35,4097,4097,4,0));
    if(show_flows)return 0;
    refusals(args(35,248320,248320,8,1));refusals(args(128,248320,79591,4,0));
    puts("Original sorted top-k selection/sort/existing-ID gather/separate copies and all failure frontiers PASS (HOST ONLY; NO CUDA ARITHMETIC)");return 0;
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *s,lie_error *e) {return lie_cuda_topk_launch(a,z,s,e);}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *s,lie_error *e) {return lie_cuda_sort_launch(a,z,s,e);}
