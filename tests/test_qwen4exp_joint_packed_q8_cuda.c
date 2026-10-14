/* SPDX-License-Identifier: MIT */
/* GPU numerical check for the exact Q8 prefixes used by joined GDN/QSA. */
#include "lie/cuda_q8_0_mm.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { K=2560,GROUPS=K/32u };
static int gpu(cudaError_t code,const char *operation) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",operation,cudaGetErrorString(code));return 0;
}
static uint16_t bf16(float x) {
    uint32_t bits;memcpy(&bits,&x,4u);
    bits+=0x7fffu+((bits>>16u)&1u);return (uint16_t)(bits>>16u);
}
static int8_t code(uint32_t n,uint32_t k) {
    return (int8_t)((int)((n*7u+k*13u)%17u)-8);
}
static uint16_t scale(uint32_t n,uint32_t g) {
    static const uint16_t powers[]={0x3000u,0x3400u,0x3800u,0x3c00u};
    return powers[(n+g)%4u];
}
static float input(uint32_t k) {
    static const float values[]={-1.f,-0.5f,0.f,0.25f,0.5f,1.f};
    return values[k%6u];
}
static float scale_float(uint16_t bits) {
    return ldexpf(1.f,(int)((bits>>10u)&31u)-15);
}
static uint16_t expected(uint32_t n) {
    float total=0.f;
    for(uint32_t g=0;g<GROUPS;++g) {
        float dot=0.f;
        for(uint32_t j=0;j<32u;++j)
            dot+=input(g*32u+j)*(float)code(n,g*32u+j);
        total=fmaf(dot,scale_float(scale(n,g)),total);
    }
    return bf16(total);
}
static int run(uint32_t n,const uint32_t *probes,size_t probe_count,
    cudaStream_t stream) {
    lie_error e={0};lie_cuda_q8_0_pack_sizes layout;
    if(lie_cuda_q8_0_pack_plan(n,K,&layout,&e)!=LIE_OK) {
        fprintf(stderr,"joint pack plan: %s\n",e.message);return 0;
    }
    const size_t raw_bytes=(size_t)n*GROUPS*34u;
    const size_t output_bytes=(size_t)n*2u;
    uint8_t *host_raw=malloc(raw_bytes);
    uint16_t *host_input=malloc(K*2u),*host_plain=malloc(output_bytes),
        *host_packed=malloc(output_bytes);
    void *raw=NULL,*codes=NULL,*scales=NULL,*x=NULL,*plain=NULL,*packed=NULL;
    int ok=0;
    if(!host_raw||!host_input||!host_plain||!host_packed)goto done;
    for(uint32_t k=0;k<K;++k)host_input[k]=bf16(input(k));
    for(uint32_t row=0;row<n;++row)
        for(uint32_t group=0;group<GROUPS;++group) {
            uint8_t *block=host_raw+((size_t)row*GROUPS+group)*34u;
            uint16_t s=scale(row,group);
            memcpy(block,&s,2u);
            for(uint32_t j=0;j<32u;++j)
                block[2u+j]=(uint8_t)code(row,group*32u+j);
        }
    if(!gpu(cudaMalloc(&raw,raw_bytes),"raw allocation")||
       !gpu(cudaMalloc(&codes,(size_t)layout.code_bytes),"code allocation")||
       !gpu(cudaMalloc(&scales,(size_t)layout.scale_bytes),"scale allocation")||
       !gpu(cudaMalloc(&x,K*2u),"input allocation")||
       !gpu(cudaMalloc(&plain,output_bytes),"plain output allocation")||
       !gpu(cudaMalloc(&packed,output_bytes),"packed output allocation")||
       !gpu(cudaMemcpyAsync(raw,host_raw,raw_bytes,cudaMemcpyHostToDevice,stream),"upload Q8")||
       !gpu(cudaMemcpyAsync(x,host_input,K*2u,cudaMemcpyHostToDevice,stream),"upload input"))goto done;
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes=sizeof(a),.m=1u,.n=n,.k=K,.input_stride=K,
        .mode=LIE_CUDA_QMM_DECODE,.stream=stream,.x={x,K*2u},
        .weights={raw,raw_bytes},.output={plain,output_bytes}};
    if(lie_cuda_q8_0_mm_enqueue(&a,&e)!=LIE_OK) {
        fprintf(stderr,"raw joint decode: %s\n",e.message);goto done;
    }
    a.packed_codes=(lie_cuda_span){codes,layout.code_bytes};
    a.packed_scales=(lie_cuda_span){scales,layout.scale_bytes};
    a.output=(lie_cuda_span){packed,output_bytes};
    if(lie_cuda_q8_0_pack_enqueue(a.weights,n,K,a.packed_codes,
           a.packed_scales,stream,&e)!=LIE_OK||
       lie_cuda_q8_0_mm_enqueue(&a,&e)!=LIE_OK) {
        fprintf(stderr,"packed joint decode: %s\n",e.message);goto done;
    }
    if(!gpu(cudaStreamSynchronize(stream),"finish joint decode")||
       !gpu(cudaMemcpy(host_plain,plain,output_bytes,cudaMemcpyDeviceToHost),"read raw")||
       !gpu(cudaMemcpy(host_packed,packed,output_bytes,cudaMemcpyDeviceToHost),"read packed"))goto done;
    if(memcmp(host_plain,host_packed,output_bytes)) {
        fprintf(stderr,"joint Q8 N%u changed raw decode output\n",n);goto done;
    }
    for(size_t i=0;i<probe_count;++i) {
        uint32_t row=probes[i];
        if(row>=n||host_packed[row]!=expected(row)) {
            fprintf(stderr,"joint Q8 N%u oracle mismatch at column%u\n",n,row);
            goto done;
        }
    }
    printf("{\"joint_q8_columns\":%u,\"packed_bytes\":%llu,\"identical_outputs\":%u,\"boundary_oracles\":%zu}\n",
        n,(unsigned long long)(layout.code_bytes+layout.scale_bytes),n,probe_count);
    ok=1;
done:
    if(stream&&!gpu(cudaStreamSynchronize(stream),"retire joint work"))ok=0;
    if(raw)cudaFree(raw);
    if(codes)cudaFree(codes);
    if(scales)cudaFree(scales);
    if(x)cudaFree(x);
    if(plain)cudaFree(plain);
    if(packed)cudaFree(packed);
    free(host_raw);free(host_input);free(host_plain);free(host_packed);
    return ok;
}
int main(void) {
    int count=0;if(!gpu(cudaGetDeviceCount(&count),"query CUDA"))return 1;
    if(!count)return 77;
    cudaStream_t stream=NULL;
    if(!gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create queue"))return 1;
    const uint32_t gdn[]={0u,10239u,10240u,16383u};
    const uint32_t qsa[]={0u,12287u,12288u,12799u,12800u,13311u,
        13312u,13823u,13824u,13951u};
    int ok=run(16384u,gdn,sizeof(gdn)/sizeof(gdn[0]),stream)&&
        run(13952u,qsa,sizeof(qsa)/sizeof(qsa[0]),stream);
    if(!gpu(cudaStreamDestroy(stream),"destroy queue"))ok=0;
    return ok?0:1;
}
