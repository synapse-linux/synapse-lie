/* SPDX-License-Identifier: MIT */
/* GPU byte/alias/guard witnesses only; no CPU model forward or throughput. */
#include "../src/cuda_qwen_graph_internal.h"
#include "ple_fixture.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CUDA(x) do { cudaError_t r_=(x);if(r_!=cudaSuccess) { fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(r_));exit(3); } } while(0)
static cudaStream_t stream;
static void *allocations[512];static unsigned allocation_count,copy_cases,ple_cases,guard_cases;
static lie_error error;
static void ok(lie_status s) { if(s!=LIE_OK) { fprintf(stderr,"LIE: %s\n",error.message);exit(2); } }
static lie_cuda_span device(size_t n) {
    if(!n)return (lie_cuda_span){0};
    assert(allocation_count<512);void *p;CUDA(cudaMalloc(&p,n));allocations[allocation_count++]=p;return (lie_cuda_span){p,n};
}
static void upload(lie_cuda_span s,const void *p,size_t n) { assert(n<=s.bytes);CUDA(cudaMemcpyAsync(s.data,p,n,cudaMemcpyHostToDevice,stream)); }
static void *readback(lie_cuda_span s) { void *p=malloc(s.bytes);assert(p);CUDA(cudaMemcpyAsync(p,s.data,s.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void exact(lie_cuda_span s,const void *want) { void *p=readback(s);assert(!memcmp(p,want,s.bytes));free(p); }
static void sentinel(lie_cuda_span s) { unsigned char *p=readback(s);for(size_t i=0;i<s.bytes;++i)assert(p[i]==0xa5);free(p); }
static void fill_bf(lie_cuda_span s,uint16_t base) {
    uint16_t *p=malloc(s.bytes);assert(p);for(size_t i=0;i<s.bytes/2;++i)p[i]=base;upload(s,p,s.bytes);CUDA(cudaStreamSynchronize(stream));free(p);
}
static void copy_check(unsigned rows) {
    size_t n=(size_t)rows*2560*4*2;lie_cuda_span input=device(n),output=device(n),guard=device(4);
    unsigned char *p=malloc(n);assert(p);for(size_t i=0;i<n;++i)p[i]=(unsigned char)(i*73+i/97+rows);
    unsigned zero=0;upload(input,p,n);upload(guard,&zero,4);CUDA(cudaStreamSynchronize(stream));
    ok(lie_qwen_graph_copy_enqueue(input,output,n,guard,stream,&error));exact(output,p);++copy_cases;
    /* Raw F32 PSS selection is exact, including arbitrary bit patterns. */
    size_t rb=10*4*4;lie_cuda_span pss=device(rows*rb);unsigned char *q=malloc(pss.bytes);assert(q);
    for(size_t i=0;i<pss.bytes;++i)q[i]=(unsigned char)(i*31+rows);
    upload(pss,q,pss.bytes);CUDA(cudaStreamSynchronize(stream));
    lie_cuda_span selected={(char*)pss.data+(rows-1)*rb,rb},first={pss.data,rb};
    ok(lie_qwen_graph_copy_enqueue(selected,first,rb,guard,stream,&error));exact(first,q+(rows-1)*rb);++copy_cases;
    const unsigned stops[]={1,8,0x80000000u};lie_cuda_span unread=device(n);
    for(unsigned i=0;i<3;++i) {
        upload(guard,&stops[i],4);CUDA(cudaMemsetAsync(output.data,0xa5,n,stream));CUDA(cudaStreamSynchronize(stream));
        ok(lie_qwen_graph_copy_enqueue(unread,output,n,guard,stream,&error));sentinel(output);exact(guard,&stops[i]);++guard_cases;
    }
    free(q);free(p);
}
static void ple_check(unsigned rows,unsigned mode) {
    lie_cuda_ple_args a=lie_test_ple_make(rows,512,4,1,32,4,3,mode,stream,device);lie_cuda_span *p[27];lie_test_ple_spans(&a,p);
    const unsigned inputs[]={LIE_PLE_WORDS,LIE_PLE_SCALES,LIE_PLE_BIASES,LIE_PLE_H,LIE_PLE_NK,LIE_PLE_NQ,LIE_PLE_NC,LIE_PLE_CW,LIE_PLE_TAIL};
    for(unsigned i=0;i<sizeof(inputs)/sizeof(*inputs);++i)CUDA(cudaMemsetAsync(p[inputs[i]]->data,0,p[inputs[i]]->bytes,stream));
    for(unsigned i=LIE_PLE_BUFFER_COUNT;i<27;++i)CUDA(cudaMemsetAsync(p[i]->data,0,p[i]->bytes,stream));
    for(unsigned i=LIE_PLE_NK;i<=LIE_PLE_NC;++i) {
        float *ones=malloc(p[i]->bytes);assert(ones);for(size_t j=0;j<p[i]->bytes/4;++j)ones[j]=1.f;
        upload(*p[i],ones,p[i]->bytes);CUDA(cudaStreamSynchronize(stream));free(ones);
    }
    fill_bf(a.buffers[LIE_PLE_SCALES],0x3a80);fill_bf(a.buffers[LIE_PLE_BIASES],0x3b80);
    fill_bf(a.key.scales,0x3a80);fill_bf(a.key.biases,0x3b80);fill_bf(a.value.scales,0x3a80);fill_bf(a.value.biases,0x3b80);
    fill_bf(a.buffers[LIE_PLE_CW],0x3c80);fill_bf(a.buffers[LIE_PLE_TAIL],0x3b80);
    uint16_t *h=malloc(a.buffers[LIE_PLE_H].bytes);assert(h);for(size_t i=0;i<a.buffers[LIE_PLE_H].bytes/2;++i)h[i]=(uint16_t)(0x3e00+i%127);
    upload(a.buffers[LIE_PLE_H],h,a.buffers[LIE_PLE_H].bytes);unsigned zero=0;upload(a.buffers[LIE_PLE_UPSTREAM_STATUS],&zero,4);CUDA(cudaStreamSynchronize(stream));
    ok(lie_cuda_ple_enqueue(&a,&error));exact(a.buffers[LIE_PLE_STATUS],&zero);
    void *out=readback(a.buffers[LIE_PLE_OUT]),*normed=readback(a.buffers[LIE_PLE_NROW]);
    lie_cuda_ple_args b=a;b.buffers[LIE_PLE_H]=device(a.buffers[LIE_PLE_H].bytes);b.buffers[LIE_PLE_OUT]=b.buffers[LIE_PLE_H];
    upload(b.buffers[LIE_PLE_H],h,b.buffers[LIE_PLE_H].bytes);CUDA(cudaStreamSynchronize(stream));
    assert(lie_cuda_ple_validate(&b,&error)==LIE_INVALID);ok(lie_cuda_ple_inplace_enqueue(&b,&error));
    exact(b.buffers[LIE_PLE_STATUS],&zero);exact(b.buffers[LIE_PLE_OUT],out);exact(b.buffers[LIE_PLE_NROW],normed);exact(a.buffers[LIE_PLE_H],h);
    lie_cuda_span tail_a=device(a.buffers[LIE_PLE_TAIL].bytes),tail_b=device(tail_a.bytes);
    ok(lie_cuda_ple_prefix_enqueue(&a,rows,tail_a,&error));ok(lie_cuda_ple_inplace_prefix_enqueue(&b,rows,tail_b,&error));void *tail=readback(tail_a);exact(tail_b,tail);free(tail);++ple_cases;
    /* Fresh numerical operands are intentionally uninitialized for initcheck. */
    b=lie_test_ple_make(rows,512,4,1,32,4,3,mode,stream,device);b.buffers[LIE_PLE_OUT]=b.buffers[LIE_PLE_H];
    const unsigned stops[]={1,8,0x80000000u};unsigned expected=LIE_PLE_UPSTREAM;
    for(unsigned i=0;i<3;++i) {
        upload(b.buffers[LIE_PLE_UPSTREAM_STATUS],&stops[i],4);CUDA(cudaMemsetAsync(b.buffers[LIE_PLE_H].data,0xa5,b.buffers[LIE_PLE_H].bytes,stream));
        CUDA(cudaMemsetAsync(tail_b.data,0xa5,tail_b.bytes,stream));CUDA(cudaStreamSynchronize(stream));
        ok(lie_cuda_ple_inplace_enqueue(&b,&error));ok(lie_cuda_ple_inplace_prefix_enqueue(&b,rows,tail_b,&error));
        exact(b.buffers[LIE_PLE_STATUS],&expected);exact(b.buffers[LIE_PLE_UPSTREAM_STATUS],&stops[i]);sentinel(b.buffers[LIE_PLE_H]);sentinel(tail_b);++guard_cases;
    }
    free(out);free(normed);free(h);
}
int main(void) {
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    const unsigned rows[]={1,33,2048};for(unsigned i=0;i<3;++i)copy_check(rows[i]);
    for(unsigned mode=0;mode<2;++mode) { ple_check(1,mode);ple_check(33,mode); }
    assert(copy_cases==6 && ple_cases==4 && guard_cases==21);
    CUDA(cudaStreamSynchronize(stream));while(allocation_count)CUDA(cudaFree(allocations[--allocation_count]));CUDA(cudaStreamDestroy(stream));
    printf("{\"scope\":\"GPU guarded byte copy and exact in-place PLE candidates\",\"copy_cases\":%u,\"ple_cases\":%u,\"uninitialized_guard_cases\":%u,\"exact\":true,\"full_model_qualified\":false}\n",copy_cases,ple_cases,guard_cases);
    return 0;
}
