/* SPDX-License-Identifier: MIT */
/* Actual C17 cat metadata/refusal/frontiers; HOST ONLY, no CUDA payload. */
#include "cuda_cat_internal.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_cat_input inputs[257];
static lie_cuda_cat_args expected;
static lie_cuda_cat_sizes expected_sizes;
static lie_cuda_cat_cursor cursor;
static uint32_t calls,fail_at;
static void same_batch(const lie_cuda_cat_batch *x,const lie_cuda_cat_batch *y) {
    assert(x->first==y->first && x->count==y->count && x->offset==y->offset && x->kind==y->kind &&
        x->grid_x==y->grid_x && x->grid_y==y->grid_y && x->block_x==y->block_x && x->max_elements==y->max_elements &&
        x->dimensions==y->dimensions && x->trailing_size==y->trailing_size);
    for(uint32_t d=0;d<2;++d)assert(x->output_shape[d]==y->output_shape[d] && x->output_stride[d]==y->output_stride[d]);
}
lie_status lie_cuda_cat_launch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,const lie_cuda_cat_batch *b,lie_error *e) {
    (void)e;lie_cuda_cat_batch next;
    do {assert(lie_cuda_cat_next_batch(&expected,&expected_sizes,&cursor,&next));}while(!next.max_elements);
    same_batch(b,&next);
    assert(a->inputs==expected.inputs && a->stream==expected.stream && a->output.data==expected.output.data &&
        a->guard.data==expected.guard.data && z->rows==expected_sizes.rows && z->columns==expected_sizes.columns &&
        z->batch_size==expected_sizes.batch_size && z->output_bytes==expected_sizes.output_bytes);
    ++calls;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_cat_args args(uint32_t scalar,uint32_t dim,uint32_t count,uint32_t common,uint32_t length,uint32_t pattern) {
    assert(count<=257);
    lie_cuda_cat_args a={.abi_version=1,.struct_bytes=sizeof(a),.scalar_bytes=scalar,.dimension=dim,.count=count,
        .multiprocessors=48,.inputs=inputs,.stream=(void *)(uintptr_t)1,
        .guard={(void *)(uintptr_t)UINT64_C(0x8000000000000),4}};
    for(uint32_t i=0;i<count;++i) {
        uint32_t size=length;
        if(pattern==3 && dim==1 && i+2>=count)size=1;
        if(pattern==4 && i<128)size=0;
        if(pattern==5)size=i?1:1024;
        uint32_t rows=dim?common:size,columns=dim?size:common,broadcast=pattern==3 && dim==1 && i+1==count;
        uint64_t n=(uint64_t)(broadcast?1:rows)*columns;
        if(!rows || !columns)n=0;
        uintptr_t p=(uintptr_t)(UINT64_C(0x10000000000)*(i+1));
        if((pattern==1 && i==0)||(pattern==6 && i==128))p+=scalar;
        inputs[i]=(lie_cuda_cat_input){.rows=rows,.columns=columns,.row_broadcast=broadcast,
            .data={n?(void *)p:NULL,n*scalar}};
    }
    lie_cuda_cat_sizes z;lie_error e={0};assert(lie_cuda_cat_plan(&a,&z,&e)==LIE_OK);
    if(z.output_bytes)a.output=(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x7000000000000)+(pattern==2?scalar:0)),z.output_bytes};
    return a;
}
static void execute(lie_cuda_cat_args a,int failures) {
    expected=a;lie_error e={0};assert(lie_cuda_cat_validate(&a,&expected_sizes,&e)==LIE_OK);
    lie_cuda_cat_cursor_init(&a,&expected_sizes,&cursor);calls=fail_at=0;
    assert(lie_cuda_cat_enqueue(&a,&e)==LIE_OK);uint32_t total=calls;
    if(failures)for(uint32_t f=1;f<=total;++f) {
        lie_cuda_cat_cursor_init(&a,&expected_sizes,&cursor);calls=0;fail_at=f;
        assert(lie_cuda_cat_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==f);
    }
    fail_at=0;
}
static void refuse(lie_cuda_cat_args a) {
    lie_error e={0};lie_cuda_cat_sizes marker,z;memset(&marker,0xa5,sizeof(marker));z=marker;
    assert(lie_cuda_cat_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&marker,&z,sizeof(z)));
    calls=0;assert(lie_cuda_cat_enqueue(&a,&e)==LIE_INVALID && !calls);
}
static void refusals(void) {
    lie_cuda_cat_args a=args(8,1,257,35,1024,0),bad=a;
    bad.abi_version=2;refuse(bad);bad=a;--bad.struct_bytes;refuse(bad);bad=a;bad.scalar_bytes=1;refuse(bad);
    bad=a;bad.dimension=2;refuse(bad);bad=a;bad.count=1;refuse(bad);bad=a;bad.count=65536;refuse(bad);
    bad=a;bad.inputs=NULL;refuse(bad);bad=a;bad.stream=NULL;refuse(bad);bad=a;bad.multiprocessors=0;refuse(bad);
    bad=a;bad.output.data=a.guard.data;refuse(bad);bad=a;--bad.output.bytes;refuse(bad);
    bad=a;bad.guard.data=a.output.data;refuse(bad);bad=a;--bad.guard.bytes;refuse(bad);
    /* Refuse a late-batch loan before submitting even the first batch. */
    lie_cuda_cat_input saved=inputs[256];--inputs[256].data.bytes;refuse(a);inputs[256]=saved;
    inputs[256].data.data=a.output.data;refuse(a);inputs[256]=saved;
    inputs[256].row_broadcast=2;refuse(a);inputs[256]=saved;
    ++inputs[256].rows;refuse(a);inputs[256]=saved;
    inputs[256].columns=INT32_MAX;refuse(a);inputs[256]=saved;
    /* The original boundary is elements, so >2GiB payload is still admitted. */
    a=args(8,0,2,1,134217729,0);execute(a,0);
    inputs[0].rows=INT32_MAX;refuse(a);
    a=args(8,1,2,0,4,0);execute(a,0);assert(!a.output.bytes);
    inputs[0].data=(lie_cuda_span){(void *)(uintptr_t)16,8};refuse(a);
    /* Read-only input aliases are legal, as in torch.cat([t,t]). */
    a=args(8,1,2,35,1024,0);inputs[1].data=inputs[0].data;execute(a,1);
}
static void emit(lie_cuda_cat_args a) {
    lie_error e={0};lie_cuda_cat_sizes z;assert(lie_cuda_cat_validate(&a,&z,&e)==LIE_OK);
    printf("{\"args\":[%u,%u,%u,%u,%llu],\"inputs\":[",a.scalar_bytes,a.dimension,a.count,a.multiprocessors,(unsigned long long)(uintptr_t)a.output.data);
    for(uint32_t i=0;i<a.count;++i)printf("%s[%u,%u,%u,%llu]",i?",":"",inputs[i].rows,inputs[i].columns,inputs[i].row_broadcast,
        (unsigned long long)(uintptr_t)inputs[i].data.data);
    printf("],\"plan\":[%u,%u,%u,%u,%u,%llu,%llu],\"batches\":[",z.rows,z.columns,z.all_contiguous,z.batch_size,z.batches,
        (unsigned long long)z.elements,(unsigned long long)z.output_bytes);
    lie_cuda_cat_cursor c;lie_cuda_cat_cursor_init(&a,&z,&c);lie_cuda_cat_batch b;uint32_t comma=0;
    while(lie_cuda_cat_next_batch(&a,&z,&c,&b))if(b.max_elements) {
        printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]",comma++?",":"",b.first,b.count,b.offset,b.kind,b.grid_x,b.grid_y,b.block_x,
            b.max_elements,b.dimensions,b.trailing_size,b.output_shape[0],b.output_shape[1],b.output_stride[0],b.output_stride[1]);
    }
    puts("]}");
}
int main(int argc,char **argv) {
    int json=argc==2 && !strcmp(argv[1],"--plan-json");assert(argc==1 || json);
    const uint32_t scalars[]={2,4,8},counts[]={2,5,64,65,128,129,257},commons[]={1,2,35},lengths[]={1,2,31,128,1024};
    for(uint32_t s=0;s<3;++s)for(uint32_t d=0;d<2;++d)for(uint32_t n=0;n<7;++n)
    for(uint32_t c=0;c<3;++c)for(uint32_t l=0;l<5;++l)for(uint32_t p=0;p<7;++p) {
        lie_cuda_cat_args a=args(scalars[s],d,counts[n],commons[c],lengths[l],p);
        if(json)emit(a);else execute(a,p==6 || p==3);
    }
    /* Actual full/reduced vocabularies exercise the original SM grid cap. */
    const uint32_t vocabularies[]={79591,248320};
    for(uint32_t s=0;s<3;++s)for(uint32_t v=0;v<2;++v)for(uint32_t p=0;p<3;++p) {
        lie_cuda_cat_args a=args(scalars[s],0,5,vocabularies[v],7,p);
        if(json)emit(a);else execute(a,1);
    }
    /* Expanded input rows on axis0 also need original strided metadata. */
    for(uint32_t s=0;s<3;++s) {
        lie_cuda_cat_args a=args(scalars[s],0,5,31,7,0);
        inputs[4].row_broadcast=1;inputs[4].data.bytes=(uint64_t)31*scalars[s];
        if(json)emit(a);else execute(a,1);
    }
    if(!json){refusals();puts("Original cat C17 batches, scalar domains, broadcasts, alignment and late refusal PASS (HOST ONLY; NO CUDA ARITHMETIC)");}
    return 0;
}
