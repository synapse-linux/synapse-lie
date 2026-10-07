/* SPDX-License-Identifier: MIT */
/* Descriptor and refusal tests only; no CUDA arithmetic or CPU model forward. */
#include "cuda_pointwise_internal.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_pointwise_args expected;
static lie_cuda_pointwise_sizes expected_sizes;
static uint32_t calls,fail_launch;
static uint64_t bits(double d) {uint64_t b;memcpy(&b,&d,8);return b;}
static void same_sizes(const lie_cuda_pointwise_sizes *x,const lie_cuda_pointwise_sizes *y) {
    assert(x->op==y->op && x->rows==y->rows && x->columns==y->columns && x->arity==y->arity &&
        x->input_scalar_bytes==y->input_scalar_bytes && x->output_scalar_bytes==y->output_scalar_bytes &&
        x->kind==y->kind && x->block_threads==y->block_threads && x->thread_work==y->thread_work &&
        x->vector_size==y->vector_size && x->dimensions==y->dimensions && x->grid_x==y->grid_x &&
        x->needs_cast==y->needs_cast && x->elements==y->elements && x->input_bytes==y->input_bytes &&
        x->other_bytes==y->other_bytes && x->output_bytes==y->output_bytes &&
        bits(x->scalar)==bits(y->scalar) && x->integer==y->integer);
    for(uint32_t d=0;d<2;++d) {
        assert(x->shape[d]==y->shape[d]);
        for(uint32_t i=0;i<3;++i)assert(x->strides[i][d]==y->strides[i][d]);
    }
}
lie_status lie_cuda_pointwise_launch(const lie_cuda_pointwise_args *a,const lie_cuda_pointwise_sizes *z,lie_error *e) {
    (void)e;++calls;same_sizes(z,&expected_sizes);
    assert(a->op==expected.op && a->stream==expected.stream && a->rows==expected.rows && a->columns==expected.columns);
    assert(a->input.data==expected.input.data && a->output.data==expected.output.data &&
        a->other.data==expected.other.data && a->guard.data==expected.guard.data);
    return fail_launch?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_pointwise_args args(uint32_t op,uint32_t rows,uint32_t columns,uint32_t unaligned) {
    lie_cuda_pointwise_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=op,.rows=rows,.columns=columns,
        .scalar=0.7,.integer=-1,.stream=(void *)(uintptr_t)1};
    lie_cuda_pointwise_sizes z;lie_error e={0};
    assert(lie_cuda_pointwise_plan(&a,&z,&e)==LIE_OK);
    lie_cuda_span *spans[]={&a.output,&a.input,&a.other,&a.guard};
    uint64_t sizes[]={z.output_bytes,z.input_bytes,z.other_bytes,4};
    for(uint32_t i=0;i<4;++i)if(sizes[i])
        *spans[i]=(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(i+1)+8*unaligned),sizes[i]};
    return a;
}
static void execute(lie_cuda_pointwise_args a) {
    lie_error e={0};expected=a;calls=fail_launch=0;
    assert(lie_cuda_pointwise_validate(&a,&expected_sizes,&e)==LIE_OK);
    assert(lie_cuda_pointwise_enqueue(&a,&e)==LIE_OK && calls==1);
    calls=0;fail_launch=1;
    assert(lie_cuda_pointwise_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==1);fail_launch=0;
}
static void refuse(lie_cuda_pointwise_args a) {
    lie_error e={0};lie_cuda_pointwise_sizes marker,z;
    memset(&marker,0xa5,sizeof(marker));z=marker;calls=0;
    assert(lie_cuda_pointwise_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&marker,&z,sizeof(z)));
    assert(lie_cuda_pointwise_enqueue(&a,&e)==LIE_INVALID && !calls);
}
static void failures(uint32_t op) {
    lie_cuda_pointwise_args a=args(op,35,1025,0),bad=a;
    bad.abi_version=2;refuse(bad);bad=a;--bad.struct_bytes;refuse(bad);
    bad=a;bad.op=12;refuse(bad);bad=a;bad.rows=0;refuse(bad);bad=a;bad.rows=65536;refuse(bad);
    bad=a;bad.columns=0;refuse(bad);bad=a;bad.columns=INT32_MAX;refuse(bad);bad=a;bad.stream=NULL;refuse(bad);
    lie_cuda_pointwise_sizes z;lie_error e={0};assert(lie_cuda_pointwise_plan(&a,&z,&e)==LIE_OK);
    uint64_t sizes[]={z.output_bytes,z.input_bytes,z.other_bytes,4};
    uint32_t alignment[]={z.output_scalar_bytes,z.input_scalar_bytes,8,4};
    for(uint32_t i=0;i<4;++i) {
        bad=a;lie_cuda_span *spans[]={&bad.output,&bad.input,&bad.other,&bad.guard};
        if(sizes[i]) {
            --spans[i]->bytes;refuse(bad);bad=a;
            spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);refuse(bad);bad=a;
            spans[i]->data=NULL;refuse(bad);bad=a;
            spans[i]->data=(void *)(UINTPTR_MAX&~(uintptr_t)(alignment[i]-1));refuse(bad);
        } else {spans[i]->data=(void *)(uintptr_t)16;refuse(bad);}
        for(uint32_t j=i+1;j<4;++j)if(sizes[i] && sizes[j]) {
            bad=a;spans[j]->data=spans[i]->data;refuse(bad);
            bad=a;spans[j]->data=(void *)((uintptr_t)spans[i]->data+sizes[i]-8);refuse(bad);
        }
    }
    if(op==LIE_POINT_DIV_F64_SCALAR) {
        const double invalid[]={0.0,-0.0,INFINITY,-INFINITY,NAN};
        for(uint32_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i){bad=a;bad.scalar=invalid[i];refuse(bad);}
    }
}
static void descriptor_cases(int report) {
    static const uint32_t rows[]={1,2,35,127,128,65535};
    static const uint32_t columns[]={1,2,127,128,511,512,513,1023,1024,1025,79591,248320};
    for(uint32_t op=0;op<=LIE_POINT_FILL_F64;++op)
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c)
    for(uint32_t misaligned=0;misaligned<2;++misaligned) {
        if((uint64_t)rows[r]*columns[c]>((uint64_t)INT32_MAX+7)/8)continue;
        lie_cuda_pointwise_args a=args(op,rows[r],columns[c],misaligned);
        lie_cuda_pointwise_sizes z;lie_error e={0};assert(lie_cuda_pointwise_validate(&a,&z,&e)==LIE_OK);
        if(report) {
            printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld]\n",
                op,rows[r],columns[c],misaligned,z.kind,z.block_threads,z.thread_work,z.vector_size,z.dimensions,z.grid_x,z.needs_cast,z.arity,
                (unsigned long long)z.elements,(unsigned long long)z.input_bytes,(unsigned long long)z.other_bytes,(unsigned long long)z.output_bytes,
                (long long)z.shape[0],(long long)z.shape[1],(long long)z.strides[0][0],(long long)z.strides[0][1],
                (long long)z.strides[1][0],(long long)z.strides[1][1],(long long)z.strides[2][0],(long long)z.strides[2][1]);
        } else execute(a);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")){descriptor_cases(1);return 0;}
    assert(argc==1);descriptor_cases(0);
    for(uint32_t op=0;op<=LIE_POINT_FILL_F64;++op)failures(op);
    const double temperatures[]={0.000001,0.01,0.1,0.7,1.0,1.1,2.0,10.0};
    for(uint32_t i=0;i<sizeof(temperatures)/sizeof(temperatures[0]);++i) {
        lie_cuda_pointwise_args a=args(LIE_POINT_DIV_F64_SCALAR,35,248320,0);a.scalar=temperatures[i];
        lie_cuda_pointwise_sizes z;lie_error e={0};assert(lie_cuda_pointwise_plan(&a,&z,&e)==LIE_OK);
        volatile double host_temperature=temperatures[i];assert(bits(z.scalar)==bits(1.0/host_temperature));
    }
    puts("Original pointwise descriptors, reciprocal, alignment, loans and refusal PASS (HOST ONLY; NO CUDA ARITHMETIC)");
    return 0;
}
