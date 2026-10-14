/* SPDX-License-Identifier: MIT */
/* Actual C17 planner/dispatcher over inert device endpoints. NO GPU/CPU
 * neural arithmetic, original-weight inference or performance evidence. */
#include "cuda_row_reduce_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static uint32_t launches,resets,fail_launch,fail_reset,observed[LIE_ROW_STEPS];
static lie_cuda_row_reduce_args expected;
static lie_cuda_row_reduce_sizes expected_sizes;
cudaError_t cudaMemsetAsync(void *pointer,int value,size_t bytes,cudaStream_t stream) {
    ++resets;
    assert(pointer==(unsigned char *)expected.scratch.data+expected_sizes.semaphore_offset);
    assert(value==0 && bytes==expected_sizes.semaphore_bytes && stream==expected.stream);
    return resets==fail_reset?cudaErrorUnknown:cudaSuccess;
}
const char *cudaGetErrorString(cudaError_t value) {(void)value;return "Inert reduction failure";}
lie_status lie_cuda_row_reduce_launch(uint32_t op,const lie_cuda_row_reduce_args *a,
    const lie_cuda_row_reduce_sizes *z,lie_error *e) {
    (void)e;
    assert(op<LIE_ROW_STEPS && launches<LIE_ROW_STEPS);
    assert(!memcmp(a,&expected,sizeof(*a)) && !memcmp(z,&expected_sizes,sizeof(*z)));
    observed[launches++]=op;
    uint32_t clears=0;for(uint32_t i=0;i<launches;++i)clears+=observed[i]==LIE_ROW_MAX_INDEX || observed[i]==LIE_ROW_AMAX || observed[i]==LIE_ROW_SUM;
    assert(resets==(z->semaphore_bytes?clears:0));
    return launches==fail_launch?LIE_BACKEND_FAILED:LIE_OK;
}
static const lie_cuda_row_reduce_device devices[]={{48,1536},{132,2048},{1,512}};
static const uint32_t columns[]={1,2,3,4,7,31,32,63,64,127,128,129,511,512,
    2048,79591,248320,262144,1048576,33554431};
static void plan_rows(void) {
    lie_error e={0};lie_cuda_row_reduce_sizes z;
    for(uint32_t p=0;p<sizeof(devices)/sizeof(devices[0]);++p)
    for(uint32_t n=1;n<=16;++n)
    for(uint32_t v=0;v<sizeof(columns)/sizeof(columns[0]);++v) {
        assert(lie_cuda_row_reduce_plan(n,columns[v],devices+p,&z,&e)==LIE_OK);
        const lie_cuda_row_reduce_config *c=&z.config;
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%u,%u]\n",
            n,columns[v],devices[p].multiprocessors,devices[p].max_threads_per_multiprocessor,
            c->block_width,c->block_height,c->num_threads,c->step_input,c->step_output,
            c->ctas_per_output,c->grid_x,c->input_mult[0],c->input_mult[1],c->input_mult[2],
            c->output_mult[0],c->output_mult[1],c->vectorize_input,c->output_vec_size,
            (unsigned long long)z.global_bytes,(unsigned long long)z.semaphore_bytes,
            z.max_shared_bytes,z.scalar_shared_bytes);
    }
}
static lie_cuda_row_reduce_args args(uint32_t rows,uint32_t vocab) {
    lie_cuda_row_reduce_sizes z;lie_error e={0};
    assert(lie_cuda_row_reduce_plan(rows,vocab,devices,&z,&e)==LIE_OK);
    lie_cuda_row_reduce_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.columns=vocab,
        .device=devices[0],.stream=(void *)(uintptr_t)1};
    a.input=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x100000000),z.input_bytes};
    a.scratch=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x200000000),z.scratch_bytes};
    a.maximum=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x300000000),z.max_bytes};
    a.first_index=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x400000000),z.index_bytes};
    a.logsumexp=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x500000000),z.lse_bytes};
    a.guard=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x600000000),4};return a;
}
static void execute(lie_cuda_row_reduce_args a) {
    lie_error e={0};expected=a;
    assert(lie_cuda_row_reduce_validate(&a,&expected_sizes,&e)==LIE_OK);
    launches=resets=fail_launch=fail_reset=0;
    assert(lie_cuda_row_reduce_enqueue(&a,&e)==LIE_OK && launches==LIE_ROW_STEPS);
    for(uint32_t i=0;i<LIE_ROW_STEPS;++i)assert(observed[i]==i);
    assert(resets==(expected_sizes.semaphore_bytes?3u:0u));
    for(uint32_t failure=1;failure<=LIE_ROW_STEPS;++failure) {
        launches=resets=0;fail_launch=failure;
        assert(lie_cuda_row_reduce_enqueue(&a,&e)==LIE_BACKEND_FAILED && launches==failure);
    }
    fail_launch=0;
    if(expected_sizes.semaphore_bytes)for(uint32_t failure=1;failure<=3;++failure) {
        launches=resets=0;fail_reset=failure;
        assert(lie_cuda_row_reduce_enqueue(&a,&e)==LIE_BACKEND_FAILED && resets==failure);
        assert(launches==(failure==1?0u:failure==2?1u:LIE_ROW_SUM));
    }
    fail_reset=0;
}
static void refusal(void) {
    lie_error e={0};lie_cuda_row_reduce_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_row_reduce_sizes z=marker;
    assert(lie_cuda_row_reduce_plan(0,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_row_reduce_plan(17,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_row_reduce_plan(1,0,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_row_reduce_plan(16,INT32_MAX,devices,&z,&e)==LIE_INVALID);
    lie_cuda_row_reduce_sizes edge;
    assert(lie_cuda_row_reduce_plan(1,536870912,devices,&edge,&e)==LIE_OK);
    assert(lie_cuda_row_reduce_plan(1,536870913,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_row_reduce_plan(1,1,NULL,&z,&e)==LIE_INVALID);
    lie_cuda_row_reduce_device bad={0,1536};
    assert(lie_cuda_row_reduce_plan(1,1,&bad,&z,&e)==LIE_INVALID);
    bad=(lie_cuda_row_reduce_device){UINT32_MAX,UINT32_MAX};
    assert(lie_cuda_row_reduce_plan(1,1,&bad,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
    lie_cuda_row_reduce_args a=args(16,79591);
    a.abi_version=0;assert(lie_cuda_row_reduce_validate(&a,&z,&e)==LIE_INVALID);a.abi_version=1;
    --a.struct_bytes;assert(lie_cuda_row_reduce_validate(&a,&z,&e)==LIE_INVALID);++a.struct_bytes;
    a.stream=NULL;assert(lie_cuda_row_reduce_validate(&a,&z,&e)==LIE_INVALID);a.stream=(void *)(uintptr_t)1;
    for(uint32_t i=0;i<6;++i) {
        lie_cuda_row_reduce_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.scratch,&invalid.maximum,&invalid.first_index,&invalid.logsumexp,&invalid.guard};
        --spans[i]->bytes;assert(lie_cuda_row_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
        ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
        assert(lie_cuda_row_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
        spans[i]->data=(void *)(uintptr_t)(UINTPTR_MAX-3);
        assert(lie_cuda_row_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j) {
        lie_cuda_row_reduce_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.scratch,&invalid.maximum,&invalid.first_index,&invalid.logsumexp,&invalid.guard};
        spans[j]->data=spans[i]->data;
        assert(lie_cuda_row_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    assert(!memcmp(&z,&marker,sizeof(z)));
    launches=resets=0;a.maximum.data=a.scratch.data;
    assert(lie_cuda_row_reduce_enqueue(&a,&e)==LIE_INVALID && !launches && !resets);
}
static void separate(lie_cuda_row_reduce_args a) {
    lie_error e={0};expected=a;assert(lie_cuda_row_reduce_validate(&a,&expected_sizes,&e)==LIE_OK);
    launches=resets=fail_launch=fail_reset=0;
    assert(lie_cuda_row_reduce_enqueue_lse(&a,&e)==LIE_OK && launches==9);
    for(uint32_t i=0;i<9;++i)assert(observed[i]==i+1);
    assert(lie_cuda_row_reduce_enqueue_max_index(&a,&e)==LIE_OK && launches==10 && observed[9]==0);
    assert(resets==(expected_sizes.semaphore_bytes?3u:0u));
    for(uint32_t failure=1;failure<=9;++failure){launches=resets=0;fail_launch=failure;
        assert(lie_cuda_row_reduce_enqueue_lse(&a,&e)==LIE_BACKEND_FAILED && launches==failure);}
    launches=resets=0;fail_launch=1;assert(lie_cuda_row_reduce_enqueue_max_index(&a,&e)==LIE_BACKEND_FAILED && launches==1);
    fail_launch=0;launches=resets=0;a.maximum.data=a.scratch.data;
    assert(lie_cuda_row_reduce_enqueue_lse(&a,&e)==LIE_INVALID && !launches && !resets);
    assert(lie_cuda_row_reduce_enqueue_max_index(&a,&e)==LIE_INVALID && !launches && !resets);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")) {plan_rows();return 0;}
    assert(argc==1);refusal();
    execute(args(1,79591));execute(args(16,79591));execute(args(2,248320));
    execute(args(7,127));execute(args(16,1));
    separate(args(1,79591));separate(args(1,37));
    puts("Original F32 reduction geometry, loans, C17 enqueue order/failures PASS (HOST ONLY; NO CUDA ARITHMETIC)");
    return 0;
}
