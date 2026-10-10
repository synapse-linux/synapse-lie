/* SPDX-License-Identifier: MIT */
/* HOST descriptors and refusal only; no GPU arithmetic or CPU model forward. */
#include "cuda_gather_internal.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_gather_args expected;
static lie_cuda_gather_sizes expected_sizes;
static uint32_t calls,fail_launch;
static void equal_sizes(const lie_cuda_gather_sizes *x,const lie_cuda_gather_sizes *y) {
    assert(x->rows==y->rows && x->source_columns==y->source_columns && x->columns==y->columns &&
        x->dimensions==y->dimensions && x->block_threads==y->block_threads && x->thread_work==y->thread_work &&
        x->grid_x==y->grid_x && x->elements==y->elements && x->input_bytes==y->input_bytes &&
        x->index_bytes==y->index_bytes && x->output_bytes==y->output_bytes);
    for(uint32_t dim=0;dim<2;++dim) {
        assert(x->shape[dim]==y->shape[dim]);
        for(uint32_t arg=0;arg<3;++arg)assert(x->strides[arg][dim]==y->strides[arg][dim]);
    }
}
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,lie_error *e) {
    (void)e;++calls;
    assert(a->abi_version==expected.abi_version && a->struct_bytes==expected.struct_bytes &&
        a->rows==expected.rows && a->source_columns==expected.source_columns && a->columns==expected.columns &&
        a->stream==expected.stream && !memcmp(&a->input,&expected.input,sizeof(a->input)) &&
        !memcmp(&a->indices,&expected.indices,sizeof(a->indices)) && !memcmp(&a->output,&expected.output,sizeof(a->output)) &&
        !memcmp(&a->guard,&expected.guard,sizeof(a->guard)));
    equal_sizes(z,&expected_sizes);
    return fail_launch?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_gather_args args(uint32_t rows,uint32_t source,uint32_t columns) {
    lie_cuda_gather_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.source_columns=source,
        .columns=columns,.stream=(void *)(uintptr_t)1};
    lie_cuda_gather_sizes z;lie_error e={0};
    assert(lie_cuda_gather_i64_plan(rows,source,columns,&z,&e)==LIE_OK);
    lie_cuda_span *spans[]={&a.output,&a.input,&a.indices,&a.guard};
    uint64_t bytes[]={z.output_bytes,z.input_bytes,z.index_bytes,4};
    for(uint32_t i=0;i<4;++i)*spans[i]=(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(i+1)),bytes[i]};
    return a;
}
static void execute(lie_cuda_gather_args a) {
    lie_error e={0};expected=a;calls=fail_launch=0;
    assert(lie_cuda_gather_i64_validate(&a,&expected_sizes,&e)==LIE_OK);
    assert(lie_cuda_gather_i64_enqueue(&a,&e)==LIE_OK && calls==1);
    calls=0;fail_launch=1;
    assert(lie_cuda_gather_i64_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==1);fail_launch=0;
}
static void refusals(lie_cuda_gather_args a) {
    lie_error e={0};lie_cuda_gather_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_gather_sizes z=marker;
    assert(lie_cuda_gather_i64_plan(0,10,1,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(65536,10,1,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(1,0,1,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(1,10,0,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(1,10,11,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(65535,248320,1,&z,&e)==LIE_INVALID);
    assert(lie_cuda_gather_i64_plan(1,INT32_MAX,1,&z,&e)==LIE_INVALID);
    assert(!memcmp(&marker,&z,sizeof(z)));
    for(uint32_t i=0;i<4;++i) {
        lie_cuda_gather_args bad=a;lie_cuda_span *spans[]={&bad.output,&bad.input,&bad.indices,&bad.guard};
        --spans[i]->bytes;assert(lie_cuda_gather_i64_validate(&bad,&z,&e)==LIE_INVALID);
        ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
        assert(lie_cuda_gather_i64_validate(&bad,&z,&e)==LIE_INVALID);
    }
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j) {
        lie_cuda_gather_args bad=a;lie_cuda_span *spans[]={&bad.output,&bad.input,&bad.indices,&bad.guard};
        spans[j]->data=spans[i]->data;
        assert(lie_cuda_gather_i64_validate(&bad,&z,&e)==LIE_INVALID);
    }
    calls=0;a.output=a.input;
    assert(lie_cuda_gather_i64_enqueue(&a,&e)==LIE_INVALID && !calls);
    assert(!memcmp(&marker,&z,sizeof(z)));
}
static void plans(void) {
    static const uint32_t rows[]={1,2,7,35,127,128,65535};
    static const uint32_t sources[]={1,2,32,128,1024,4096,4097,79591,248320};
    static const uint32_t columns[]={1,2,31,32,127,128,129,1024,4096,4097,79591,248320};
    lie_error e={0};lie_cuda_gather_sizes z;
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t s=0;s<sizeof(sources)/sizeof(sources[0]);++s)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c) {
        if(columns[c]>sources[s] || (uint64_t)rows[r]*sources[s]>((uint64_t)INT32_MAX+7)/8)continue;
        assert(lie_cuda_gather_i64_plan(rows[r],sources[s],columns[c],&z,&e)==LIE_OK);
        printf("[%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld]\n",
            z.rows,z.source_columns,z.columns,z.dimensions,z.block_threads,z.thread_work,z.grid_x,
            (unsigned long long)z.elements,(unsigned long long)z.input_bytes,
            (unsigned long long)z.index_bytes,(unsigned long long)z.output_bytes,
            (long long)z.shape[0],(long long)z.shape[1],(long long)z.strides[0][0],(long long)z.strides[0][1],
            (long long)z.strides[1][0],(long long)z.strides[1][1],(long long)z.strides[2][0],(long long)z.strides[2][1]);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")) {plans();return 0;}
    assert(argc==1);
    static const uint32_t rows[]={1,2,7,35,127,128};
    static const uint32_t columns[]={1,2,32,128,1024,4096,4097,79591,248320};
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c) {
        execute(args(rows[r],columns[c],columns[c]));
        execute(args(rows[r],columns[c],1));
    }
    execute(args(65535,4096,4096));
    refusals(args(35,248320,1024));
    puts("Original I64 gather C17 singleton/row metadata, loans and refusal PASS (HOST ONLY; NO CUDA ARITHMETIC)");return 0;
}
