/* SPDX-License-Identifier: MIT */
/* Bounded attention versus the full-window branch on the same nonzero device
 * operands. Synthetic numerics; never original-model performance evidence. */
#include "attn_tile_fixture.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CUDA(x) do { cudaError_t r=(x);if(r!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(r));assert(r==cudaSuccess); } while(0)
static cudaStream_t stream;
static lie_error error;
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(r==LIE_OK); }
static lie_cuda_span device(size_t n) { void *p=NULL;if(n)CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span p) { if(p.data)CUDA(cudaFree(p.data)); }
static void fill(lie_cuda_span p,int byte) { if(p.bytes)CUDA(cudaMemsetAsync(p.data,byte,p.bytes,stream)); }
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static void upload(lie_cuda_span p,const void *v,size_t n) { assert(n<=p.bytes);CUDA(cudaMemcpyAsync(p.data,v,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void scalar(lie_cuda_span p,unsigned v) { upload(p,&v,4); }
static void constant(lie_cuda_span p,float x,unsigned f32) {
    if(!p.bytes)return;
    void *v=malloc(p.bytes);assert(v);
    if(f32)for(size_t i=0;i<p.bytes/4;++i)((float*)v)[i]=x;
    else for(size_t i=0;i<p.bytes/2;++i)((uint16_t*)v)[i]=bf16(x);
    upload(p,v,p.bytes);free(v);
}
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) {
    assert(n<=a.bytes && n<=b.bytes);void *x=malloc(n),*y=malloc(n);assert(x && y);
    CUDA(cudaMemcpy(x,a.data,n,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(y,b.data,n,cudaMemcpyDeviceToHost));
    if(memcmp(x,y,n))fprintf(stderr,"Attention tile output mismatch (%zu bytes)\n",n);
    assert(!memcmp(x,y,n));free(x);free(y);
}
static unsigned status(lie_cuda_span p) { unsigned n;CUDA(cudaStreamSynchronize(stream));CUDA(cudaMemcpy(&n,p.data,4,cudaMemcpyDeviceToHost));return n; }
static void initialize(lie_cuda_attn_block_args *a,unsigned position) {
    lie_cuda_span *p[45];lie_test_attn_block_spans(a,p);
    for(unsigned i=0;i<45;++i)fill(*p[i],0);
    CUDA(cudaStreamSynchronize(stream));
    fill(a->input.words,0x35);fill(a->output.words,0x53);
    constant(a->input.scales,.0078125f,0);constant(a->input.biases,0,0);
    constant(a->output.scales,.0078125f,0);constant(a->output.biases,0,0);
    constant(a->prep.q_scale,1,1);constant(a->prep.k_scale,1,1);
    constant(a->prep.i_scale,1,1);constant(a->index.scale,1,1);
    float freq[32];for(unsigned i=0;i<32;++i)freq[i]=powf(10000000.0f,-(float)i/32);
    upload(a->prep.inv_freq,freq,sizeof(freq));
    uint16_t *x=malloc(a->input.x.bytes);assert(x);
    for(size_t i=0;i<a->input.x.bytes/2;++i)x[i]=bf16(((int)(i%23)-11)/128.0f);
    upload(a->input.x,x,a->input.x.bytes);free(x);
    if(a->prep.bits) { fill(a->prep.k,0x19);fill(a->prep.v,0xe7);constant(a->prep.k_scales,.03125f,0);constant(a->prep.v_scales,.03125f,0); }
    else { constant(a->prep.k,.125f,0);constant(a->prep.v,-.0625f,0); }
    scalar(a->prep.position,position);
}
static void suite(unsigned rows,unsigned tile,unsigned position,unsigned bits,unsigned mode) {
    lie_cuda_attn_block_args a=lie_test_attn_block_make(rows,4096,mode,bits,0,stream,device);
    lie_cuda_attn_block_args b=lie_test_attn_block_make(rows,4096,mode,bits,0,stream,device);
    a.prep.context=a.index.context=a.selection.context=a.attention.context=position+rows;
    b.prep.context=b.index.context=b.selection.context=b.attention.context=position+rows;
    initialize(&a,position);initialize(&b,position);lie_test_attn_tile(&b,tile,device,drop);
    ok(lie_cuda_attn_block_enqueue(&a,&error));ok(lie_cuda_attn_block_enqueue(&b,&error));
    assert(!status(a.status) && !status(b.status));
    exact(a.output.output,b.output.output,a.output.output.bytes);
    exact(a.prep.k,b.prep.k,a.prep.k.bytes);exact(a.prep.v,b.prep.v,a.prep.v.bytes);
    exact(a.index.pooled,b.index.pooled,a.index.pooled.bytes);
    if(bits) { exact(a.prep.k_scales,b.prep.k_scales,a.prep.k_scales.bytes);exact(a.prep.v_scales,b.prep.v_scales,a.prep.v_scales.bytes); }
    uint16_t *values=malloc(b.output.output.bytes);assert(values);CUDA(cudaMemcpy(values,b.output.output.data,b.output.output.bytes,cudaMemcpyDeviceToHost));
    unsigned nonzero=0;for(size_t i=0;i<b.output.output.bytes/2;++i) { uint32_t u=(uint32_t)values[i]<<16;float f;memcpy(&f,&u,4);assert(isfinite(f));nonzero|=f!=0; }assert(nonzero);free(values);
    /* The last one-row tile may complete no pool block. An earlier pool fault
     * must remain sticky, suppress the wide projection, and recover on replay. */
    scalar(b.index.scale,0x7fc00000u);fill(b.output.output,0xa5);
    ok(lie_cuda_attn_block_enqueue(&b,&error));assert(status(b.status)&LIE_ATTN_BLOCK_INDEX);
    unsigned char *bytes=malloc(b.output.output.bytes);assert(bytes);CUDA(cudaMemcpy(bytes,b.output.output.data,b.output.output.bytes,cudaMemcpyDeviceToHost));
    for(size_t i=0;i<b.output.output.bytes;++i)assert(bytes[i]==0xa5);
    free(bytes);constant(b.index.scale,1,1);
    ok(lie_cuda_attn_block_enqueue(&b,&error));assert(!status(b.status));exact(a.output.output,b.output.output,a.output.output.bytes);
    printf("{\"scope\":\"synthetic-full-vs-tiled-attention\",\"rows\":%u,\"tile\":%u,\"position\":%u,\"bits\":%u,\"prefill\":%u,\"output_cache_exact\":true,\"sticky_fault_recovery\":true}\n",rows,tile,position,bits,mode);
    lie_cuda_span *p[45],*q[45];lie_test_attn_block_spans(&a,p);lie_test_attn_block_spans(&b,q);
    for(unsigned i=0;i<45;++i) { drop(*p[i]);drop(*q[i]); }drop(b.tile_control);
}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"geometry")));
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if(argc==2) {
        suite(33,7,2047,8,0);suite(257,256,2052,8,1);suite(513,256,0,0,1);
    } else for(unsigned mode=0;mode<2;++mode)for(unsigned bits=0;bits<=8;bits+=8) {
        suite(33,7,2047,bits,mode);suite(257,256,2052,bits,mode);suite(513,256,0,bits,mode);
    }
    CUDA(cudaStreamDestroy(stream));puts("Attention tiles: PASS (SYNTHETIC GPU)");return 0;
}
