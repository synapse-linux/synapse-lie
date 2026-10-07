/* SPDX-License-Identifier: MIT */
/* Original sort launch/loan traces over inert endpoints. HOST ONLY;
 * no GPU arithmetic, neural CPU forward or performance qualification. */
#include "cuda_sort_internal.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_sort_args expected;
static lie_cuda_sort_sizes expected_sizes;
static uint32_t calls,checks,fail_call,fail_check;
static lie_cuda_sort_step observed[65536];
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *p,lie_error *e) {
    (void)e;++checks;assert(!memcmp(p,&expected.sdk,sizeof(*p)));
    return fail_check?LIE_INVALID:LIE_OK;
}
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *step,lie_error *e) {
    (void)e;assert(checks==1 && calls<65536);
    assert(!memcmp(a,&expected,sizeof(*a)) && !memcmp(z,&expected_sizes,sizeof(*z)));
    observed[calls++]=*step;return calls==fail_call?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_sort_args args(uint32_t rows,uint32_t columns,uint32_t width,uint32_t descending,uint32_t minimum_grid) {
    lie_cuda_sort_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.columns=columns,
        .scalar_bytes=width,.descending=descending,.mode=columns>4096,.stream=(void *)(uintptr_t)1};
    lie_cuda_sort_sizes z;lie_error e={0};
    assert(lie_cuda_sort_plan(rows,columns,width,descending,a.mode,minimum_grid,&z,&e)==LIE_OK);
    a.sdk=(lie_cuda_sort_sdk_plan){1,sizeof(a.sdk),300400,rows,columns,width,descending,a.mode,
        z.kind==LIE_CUDA_SORT_BITONIC || z.kind==LIE_CUDA_SORT_WARP?minimum_grid:0,
        a.mode?4096:0,z.kind==LIE_CUDA_SORT_FULL_SEGMENTS?8192:0};
    uint64_t sizes[]={z.input_bytes,z.values_bytes,z.indices_bytes,z.scratch_bytes,a.sdk.primary_bytes,a.sdk.segment_bytes,4};
    lie_cuda_span *spans[]={&a.input,&a.values,&a.indices,&a.scratch,&a.primary_scratch,&a.segment_scratch,&a.guard};
    for(uint32_t i=0;i<7;++i)if(sizes[i])
        *spans[i]=(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(i+1u)),sizes[i]};
    return a;
}
static void execute(lie_cuda_sort_args a) {
    lie_error e={0};expected=a;
    assert(lie_cuda_sort_validate(&a,&expected_sizes,&e)==LIE_OK);
    calls=checks=fail_call=fail_check=0;assert(lie_cuda_sort_enqueue(&a,&e)==LIE_OK);
    uint32_t kind=expected_sizes.kind;
    if(kind==LIE_CUDA_SORT_IDENTITY) {assert(!calls && !checks);return;}
    if(a.mode==0)assert(calls==1 && observed[0].op==LIE_SORT_INPLACE);
    else if(kind==LIE_CUDA_SORT_LARGE_SEGMENTS) {
        assert(calls==1+a.rows && observed[0].op==LIE_SORT_FILL_REVERSE);
        for(uint32_t i=1;i<calls;++i)assert(observed[i].op==LIE_SORT_PAIRS && observed[i].row==i-1);
    } else if(kind==LIE_CUDA_SORT_FULL_SEGMENTS) {
        assert(calls==4 && observed[0].op==LIE_SORT_FILL_PAIRS && observed[1].op==LIE_SORT_PAIRS &&
            observed[2].op==LIE_SORT_SEGMENT_KEYS && observed[3].op==LIE_SORT_POSTPROCESS);
    } else assert(calls==2 && observed[0].op==LIE_SORT_FILL_REVERSE && observed[1].op==LIE_SORT_SEGMENTED_PAIRS);
    uint32_t count=calls;
    /* Every failure frontier must stop submission without allocating or
     * publishing accepted State, including each original per-row sort. */
    for(uint32_t i=1;i<=count;++i) {
        calls=checks=0;fail_call=i;assert(lie_cuda_sort_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i);
    }
    calls=checks=fail_call=0;fail_check=1;
    assert(lie_cuda_sort_enqueue(&a,&e)==LIE_INVALID && checks==1 && !calls);fail_check=0;
}
static void refusal(lie_cuda_sort_args a) {
    lie_error e={0};lie_cuda_sort_sizes marker;memset(&marker,0xa5,sizeof(marker));lie_cuda_sort_sizes z=marker;
    assert(lie_cuda_sort_plan(0,10,4,1,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(65536,10,4,1,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,0,4,1,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,10,2,1,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,10,4,2,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,10,4,1,2,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,4097,4,1,0,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,4096,4,1,1,10,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(1,32,4,1,0,0,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sort_plan(65535,INT32_MAX,8,1,1,0,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
    for(uint32_t i=0;i<7;++i) {
        lie_cuda_sort_args bad=a;lie_cuda_span *spans[]={&bad.input,&bad.values,&bad.indices,&bad.scratch,&bad.primary_scratch,&bad.segment_scratch,&bad.guard};
        if(spans[i]->bytes) {
            --spans[i]->bytes;assert(lie_cuda_sort_validate(&bad,&z,&e)==LIE_INVALID);
            ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
            assert(lie_cuda_sort_validate(&bad,&z,&e)==LIE_INVALID);
        } else {spans[i]->data=(void *)(uintptr_t)256;assert(lie_cuda_sort_validate(&bad,&z,&e)==LIE_INVALID);}
    }
    for(uint32_t i=0;i<7;++i)for(uint32_t j=i+1;j<7;++j) {
        lie_cuda_sort_args bad=a;lie_cuda_span *spans[]={&bad.input,&bad.values,&bad.indices,&bad.scratch,&bad.primary_scratch,&bad.segment_scratch,&bad.guard};
        if(!spans[i]->bytes || !spans[j]->bytes)continue;
        spans[j]->data=spans[i]->data;assert(lie_cuda_sort_validate(&bad,&z,&e)==LIE_INVALID);
    }
    for(uint32_t i=0;i<9;++i) {
        lie_cuda_sort_args bad=a;uint32_t *fields[]={&bad.sdk.abi_version,&bad.sdk.struct_bytes,&bad.sdk.cub_version,
            &bad.sdk.rows,&bad.sdk.columns,&bad.sdk.scalar_bytes,&bad.sdk.descending,&bad.sdk.mode,&bad.sdk.minimum_grid};
        *fields[i]=i==2?0:*fields[i]+1;assert(lie_cuda_sort_validate(&bad,&z,&e)==LIE_INVALID);
    }
    assert(!memcmp(&z,&marker,sizeof(z)));
    calls=checks=0;a.values.data=a.indices.data;
    assert(lie_cuda_sort_enqueue(&a,&e)==LIE_INVALID && !calls && !checks);
}
static void plans(void) {
    static const uint32_t rows[]={1,2,7,35,127,128,129,65535};
    static const uint32_t columns[]={1,2,31,32,33,127,128,129,1024,1025,2048,2049,4096,4097,79591,248320,999999,1000000,1000001};
    static const uint32_t grids[]={1,2,48,512,65535};
    lie_error e={0};lie_cuda_sort_sizes z;
    for(uint32_t width=4;width<=8;width+=4)
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c)
    for(uint32_t g=0;g<sizeof(grids)/sizeof(grids[0]);++g) {
        if((uint64_t)rows[r]*columns[c]>INT32_MAX)continue;
        assert(lie_cuda_sort_plan(rows[r],columns[c],width,1,columns[c]>4096,grids[g],&z,&e)==LIE_OK);
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]\n",
            z.rows,z.columns,z.scalar_bytes,grids[g],z.kind,z.sort_size,z.block_x,z.block_y,z.grid_x,z.grid_y,z.grid_z,
            z.segment_bits,z.key_dims,z.value_dims,(unsigned long long)z.elements,(unsigned long long)z.input_bytes,
            (unsigned long long)z.values_bytes,(unsigned long long)z.indices_bytes,(unsigned long long)z.reverse_offset,
            (unsigned long long)z.pairs_offset,(unsigned long long)z.discarded_offset,(unsigned long long)z.scratch_bytes);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")) {plans();return 0;}
    assert(argc==1);
    static const uint32_t columns[]={1,2,32,33,128,129,1024,1025,2049,4096,4097,79591,248320,1000000};
    static const uint32_t rows[]={1,7,35,127,128};
    for(uint32_t width=4;width<=8;width+=4)
    for(uint32_t descending=0;descending<=1;++descending)
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c)execute(args(rows[r],columns[c],width,descending,48));
    refusal(args(35,248320,8,1,48));refusal(args(128,79591,4,0,48));
    lie_cuda_sort_args zero=args(35,79591,8,1,48);zero.sdk.primary_bytes=zero.sdk.segment_bytes=0;
    zero.primary_scratch.bytes=zero.segment_scratch.bytes=1;execute(zero);
    puts("Original small/large sort C17 loans, separate original submit/failure frontiers PASS (HOST ONLY; NO CUDA ARITHMETIC)");return 0;
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *a,const lie_cuda_sort_sizes *z,
    const lie_cuda_sort_step *s,lie_error *e) {return lie_cuda_sort_launch(a,z,s,e);}
