/* SPDX-License-Identifier: MIT */
/* Synthetic GPU projection qualification; no checkpoint or CPU model forward. */
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_gdn_internal.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { K=2560, N=16480, GROUPS=K/32, BLOCK=34 };
static const uint32_t widths[]={10240,6144,48,48};
static int gpu(cudaError_t s) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(s));return 0;
}
static uint16_t bf16(float x) {
    uint32_t b;memcpy(&b,&x,4);b+=0x7fffu+((b>>16)&1u);return (uint16_t)(b>>16);
}
static float from_bf16(uint16_t x) {uint32_t b=(uint32_t)x<<16;float f;memcpy(&f,&b,4);return f;}
static uint16_t scale_bits(uint32_t n,uint32_t g) {return (uint16_t)(0x3155u+(n*37u+g*71u)%511u);}
static float scale(uint32_t n,uint32_t g) {
    uint16_t b=scale_bits(n,g);return ldexpf(1.f+(b&1023u)/1024.f,(int)((b>>10)&31u)-15);
}
static int input(uint32_t m,uint32_t k) {return (int)((m*3u+k*7u)%9u)-4;}
static int weight(uint32_t n,uint32_t k) {return (int)((n*11u+k*3u)%256u)-128;}
static float native_weight(uint32_t n,uint32_t k) {
    return ((int)((n*11u+k*3u)%15u)-7)*0.125f+((n+k)%3u)*0x1p-16f;
}
static float native_oracle(uint32_t m,uint32_t n) {
    float sum=0.f;
    for(uint32_t k=0;k<K;++k)sum=fmaf((float)input(m,k),native_weight(n,k),sum);
    return sum;
}
static float oracle(uint32_t m,uint32_t n,uint32_t mode,uint32_t splits) {
    float sum=0.f;uint32_t per=GROUPS/splits;
    for(uint32_t s=0;s<splits;++s) {
        float part=0.f;
        for(uint32_t g=s*per;g<(s+1u)*per;++g) {
            float dot=0.f,d=scale(n,g);
            for(uint32_t v=0;v<32u;++v) {
                uint32_t k=g*32u+v;float x=(float)input(m,k),q=(float)weight(n,k);
                if(mode==LIE_CUDA_QMM_PREFILL)part=fmaf(x,from_bf16(bf16(q*d)),part);
                else dot+=x*q;
            }
            if(mode==LIE_CUDA_QMM_DECODE)part=fmaf(dot,d,part);
        }
        sum+=part;
    }
    return sum;
}
static int run(uint32_t rows,uint32_t mode,void *weights,cudaStream_t stream,uint32_t native) {
    const size_t xb=(size_t)rows*K*2u,yb=(size_t)rows*N*2u;
    uint16_t *hx=malloc(xb),*hs=malloc(yb),*hj=malloc(yb);
    void *x=NULL,*separate=NULL,*packed=NULL,*joint=NULL,*partials=NULL;
    lie_error e={0};int ok=0;unsigned differences=0;
    if(!hx||!hs||!hj)goto done;
    for(uint32_t m=0;m<rows;++m)for(uint32_t k=0;k<K;++k)hx[(size_t)m*K+k]=bf16((float)input(m,k));
    uint64_t partial_bytes=4;
    for(unsigned i=0;i<4;++i) {
        uint64_t b=0;uint32_t splits=0;
        if(lie_cuda_q8_0_mm_partial_bytes(rows,widths[i],K,&b,&splits,&e)!=LIE_OK)goto done;
        if(b>partial_bytes)partial_bytes=b;
    }
    if(native) {
        uint64_t b=0;uint32_t splits=0;
        if(lie_cuda_qwen4exp_scalar_mm_partial_bytes(rows,96,K,&b,&splits,&e)!=LIE_OK)goto done;
        if(b>partial_bytes)partial_bytes=b;
    }
    if(!gpu(cudaMalloc(&x,xb))||!gpu(cudaMalloc(&separate,yb))||
       !gpu(cudaMalloc(&packed,yb))||!gpu(cudaMalloc(&joint,yb))||
       !gpu(cudaMalloc(&partials,(size_t)partial_bytes))||
       !gpu(cudaMemcpy(x,hx,xb,cudaMemcpyHostToDevice)))goto done;
    lie_cuda_span partial={partials,partial_bytes};uint32_t begin=0;
    uint32_t split_counts[4]={0};
    for(unsigned i=0;i<4;++i) {
        uint32_t type=native&&i>=2?LIE_GGUF_F32:LIE_GGUF_Q8_0;
        uint64_t offset=type==LIE_GGUF_F32?(uint64_t)16384*GROUPS*BLOCK+(uint64_t)(begin-16384)*K*4u:(uint64_t)begin*GROUPS*BLOCK;
        lie_cuda_qwen4exp_tensor_view v={.type=type,.rank=2,
            .dimensions={K,widths[i]},.encoded={(uint8_t *)weights+offset,(uint64_t)widths[i]*(type==LIE_GGUF_Q8_0?GROUPS*BLOCK:K*4u)}};
        lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
            .m=rows,.n=widths[i],.k=K,.mode=mode,.input_stride=K,.stream=stream,
            .x={x,xb},.weights=v.encoded,.output={(uint16_t *)separate+(size_t)rows*begin,(uint64_t)rows*widths[i]*2u},.partials=partial};
        if(type==LIE_GGUF_Q8_0) {
            lie_cuda_q8_0_mm_sizes z;
            if(lie_cuda_q8_0_mm_validate(&a,&z,&e)!=LIE_OK)goto done;
            split_counts[i]=z.split_k;
        } else split_counts[i]=1u;
        if(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&v,rows,K,a.x,a.output,0,stream,partial,mode,&e)!=LIE_OK)goto done;
        begin+=widths[i];
    }
    if(lie_cuda_qwen4exp_gdn_pack_enqueue(rows,(lie_cuda_span){separate,yb},(lie_cuda_span){packed,yb},stream,&e)!=LIE_OK)goto done;
    uint32_t q8_n=native?16384u:N;
    lie_cuda_qwen4exp_tensor_view v={.type=LIE_GGUF_Q8_0,.rank=2,
        .dimensions={K,q8_n},.encoded={weights,(uint64_t)q8_n*GROUPS*BLOCK}};
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=rows,.n=q8_n,.k=K,.mode=mode,.input_stride=K,.stream=stream,
        .x={x,xb},.weights=v.encoded,.output={joint,yb},.partials=partial};
    lie_cuda_q8_0_mm_sizes z;
    if(lie_cuda_q8_0_mm_validate(&a,&z,&e)!=LIE_OK||
       lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&v,rows,K,a.x,a.output,0,stream,partial,mode,&e)!=LIE_OK)goto done;
    if(native) {
        v=(lie_cuda_qwen4exp_tensor_view){.type=LIE_GGUF_F32,.rank=2,.dimensions={K,96},
            .encoded={(uint8_t *)weights+(uint64_t)16384*GROUPS*BLOCK,UINT64_C(96)*K*4u}};
        lie_cuda_span tail={(uint16_t *)joint+(size_t)rows*16384u,(uint64_t)rows*96u*2u};
        if(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&v,rows,K,a.x,tail,0,stream,partial,mode,&e)!=LIE_OK||
           lie_cuda_qwen4exp_gdn_pack_typed_enqueue(rows,(lie_cuda_span){joint,yb},(lie_cuda_span){separate,yb},stream,&e)!=LIE_OK)goto done;
        /* Separate's original projection contents were already packed. */
        a.output=(lie_cuda_span){separate,yb};
    }
    if(!gpu(cudaStreamSynchronize(stream))||
       !gpu(cudaMemcpy(hs,packed,yb,cudaMemcpyDeviceToHost))||
       !gpu(cudaMemcpy(hj,a.output.data,yb,cudaMemcpyDeviceToHost)))goto done;
    for(size_t i=0;i<yb/2u;++i) {
        if(!isfinite(from_bf16(hs[i]))||!isfinite(from_bf16(hj[i])))goto done;
        differences+=hs[i]!=hj[i];
    }
    /* Both sides of every original-tensor boundary, last/tail columns and
     * representative row/tile boundaries. Oracles use each selected K order. */
    const uint32_t columns[]={0,1,31,32,63,64,10238,10239,10240,10241,
        16382,16383,16384,16385,16430,16431,16432,16433,16478,16479};
    const uint32_t sample_rows[]={0,rows>1?1:0,rows>16?16:0,rows-1};
    for(unsigned r=0;r<4;++r)for(unsigned c=0;c<sizeof(columns)/sizeof(*columns);++c) {
        uint32_t m=sample_rows[r],n=columns[c],group=n<10240?0:n<16384?1:n<16432?2:3;
        uint16_t es,ej;
        if(native&&n>=16384)es=ej=bf16(native_oracle(m,n));
        else {es=bf16(oracle(m,n,mode,split_counts[group]));ej=bf16(oracle(m,n,mode,z.split_k));}
        if(hs[(size_t)m*N+n]!=es||hj[(size_t)m*N+n]!=ej) {
            fprintf(stderr,"Projection oracle mismatch M%u phase%u row%u col%u split%u/%u BF16 %04x/%04x expected %04x/%04x\n",
                rows,mode,m,n,split_counts[group],z.split_k,hs[(size_t)m*N+n],hj[(size_t)m*N+n],es,ej);goto done;
        }
    }
    if(mode==LIE_CUDA_QMM_PREFILL&&differences) {
        fprintf(stderr,"Unsplit prefill projection changed %u elements\n",differences);goto done;
    }
    printf("GDN %s projection M%u phase%u: 160 sparse oracles, %zu finite outputs, PP exact/TG changed=%u, split %u/%u/%u/%u -> %u PASS\n",
        native?"Q8/F32":"Q8",rows,mode,yb,differences,split_counts[0],split_counts[1],split_counts[2],split_counts[3],z.split_k);
    ok=1;
done:
    if(!ok&&e.message[0])fprintf(stderr,"Projection: %s\n",e.message);
    /* Complete even failed submissions before retiring any borrowed span. */
    if(!gpu(cudaStreamSynchronize(stream)))ok=0;
    void *buffers[]={x,separate,packed,joint,partials};
    for(unsigned i=0;i<5;++i)if(buffers[i]&&!gpu(cudaFree(buffers[i])))ok=0;
    free(hx);free(hs);free(hj);return ok;
}
int main(void) {
    int count=0;if(!gpu(cudaGetDeviceCount(&count))||!count)return 77;
    size_t bytes=(size_t)N*GROUPS*BLOCK,mixed_bytes=(size_t)16384*GROUPS*BLOCK+(size_t)96*K*4u;
    uint8_t *encoded=malloc(mixed_bytes);void *weights=NULL;
    cudaStream_t stream=NULL;int ok=0;
    if(!encoded)return 1;
    for(uint32_t n=0;n<N;++n)for(uint32_t g=0;g<GROUPS;++g) {
        uint8_t *p=encoded+((size_t)n*GROUPS+g)*BLOCK;uint16_t d=scale_bits(n,g);
        p[0]=(uint8_t)d;p[1]=(uint8_t)(d>>8);
        for(uint32_t j=0;j<32;++j)((int8_t *)(p+2))[j]=(int8_t)weight(n,g*32+j);
    }
    if(!gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking))||
       !gpu(cudaMalloc(&weights,mixed_bytes))||!gpu(cudaMemcpy(weights,encoded,bytes,cudaMemcpyHostToDevice)))goto done;
    ok=run(1,LIE_CUDA_QMM_DECODE,weights,stream,0)&&run(1,LIE_CUDA_QMM_PREFILL,weights,stream,0)&&
       run(17,LIE_CUDA_QMM_PREFILL,weights,stream,0)&&run(2048,LIE_CUDA_QMM_PREFILL,weights,stream,0);
    if(!ok)goto done;
    for(uint32_t n=16384;n<N;++n)for(uint32_t k=0;k<K;++k) {
        float f=native_weight(n,k);memcpy(encoded+(size_t)16384*GROUPS*BLOCK+((size_t)(n-16384)*K+k)*4u,&f,4);
    }
    if(!gpu(cudaMemcpy(weights,encoded,mixed_bytes,cudaMemcpyHostToDevice))) {ok=0;goto done;}
    ok=run(1,LIE_CUDA_QMM_DECODE,weights,stream,1)&&run(1,LIE_CUDA_QMM_PREFILL,weights,stream,1)&&
       run(17,LIE_CUDA_QMM_PREFILL,weights,stream,1)&&run(2048,LIE_CUDA_QMM_PREFILL,weights,stream,1);
done:
    if(stream&&!gpu(cudaStreamSynchronize(stream)))ok=0;
    if(weights&&!gpu(cudaFree(weights)))ok=0;
    if(stream&&!gpu(cudaStreamDestroy(stream)))ok=0;
    free(encoded);return ok?0:1;
}
