/* SPDX-License-Identifier: MIT */
/* Independent original-weight FP64 dot oracle; no timing or model run. */
#include "lie/cuda_ds4_dense_prefill.h"
#include "lie/cuda_ds4_q4_decode.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int good(cudaError_t s,const char *at) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",at,cudaGetErrorString(s));return 0;
}
static uint16_t bf(float v) {
    uint32_t b;memcpy(&b,&v,4);b+=0x7fffu+((b>>16u)&1u);return (uint16_t)(b>>16u);
}
static float fb(uint16_t b) {
    uint32_t u=(uint32_t)b<<16;float v;memcpy(&v,&u,4);return v;
}
static float fh(uint16_t b) {
    const uint32_t ex=(b>>10u)&31u,fr=b&1023u;
    float v=ex?ldexpf(1.f+(float)fr/1024.f,(int)ex-15):ldexpf((float)fr,-24);
    return b&0x8000u?-v:v;
}
static float weight(const unsigned char *w,unsigned k,unsigned type) {
    if(type==LIE_GGUF_F32){float v;memcpy(&v,w+(size_t)k*4u,4);return v;}
    if(type==LIE_GGUF_Q8_0){
        const unsigned char *b=w+(k/32u)*34u;uint16_t scale;memcpy(&scale,b,2);
        return fh(scale)*(float)((const int8_t *)(b+2))[k%32u];
    }
    if(type==LIE_GGUF_Q4_0){
        const unsigned char *b=w+(k/32u)*18u;uint16_t scale;memcpy(&scale,b,2);
        const unsigned packed=b[2+k%16u];
        return fh(scale)*(float)((int)((packed>>(k%32u<16u?0u:4u))&15u)-8);
    }
    uint16_t b;memcpy(&b,w+(size_t)k*2u,2);return type==LIE_GGUF_F16?fh(b):fb(b);
}
static lie_status enqueue(const lie_cuda_ds4_dense_args *a,lie_error *e) {
    if(a->m>8u)return lie_cuda_ds4_dense_enqueue(a,e);
    if(a->weight_type!=LIE_GGUF_Q4_0)return LIE_INVALID;
    lie_cuda_ds4_q4_decode_args q={.abi_version=LIE_CUDA_DS4_Q4_DECODE_ABI,
        .struct_bytes=sizeof(q),.m=a->m,.n=a->n,.k=a->k,.input_stride=a->input_stride,
        .output_f32=a->output_f32,.stream=a->stream,.x=a->x,.weights=a->weights,
        .output=a->output,.guard=a->guard};
    return lie_cuda_ds4_q4_decode_enqueue(&q,e);
}
static int one(void *handle,cudaStream_t stream,unsigned m,unsigned n,unsigned k,
    unsigned type,unsigned precision,unsigned f32) {
    int ok=0;lie_error e={0};lie_cuda_ds4_dense_sizes z;
    if(lie_cuda_ds4_dense_plan(m<32u?32u:m,n,k,type,precision,&z,&e)!=LIE_OK)return 0;
    const unsigned stride=k+3u;
    const size_t xb=(size_t)m*stride*2u,wb=(size_t)z.weight_bytes;
    const size_t ob=(size_t)m*n*(f32?4u:2u),rb=wb/n;
    uint16_t *x=malloc(xb);unsigned char *w=malloc(wb),*y=malloc(ob),*copy=malloc(xb>wb?xb:wb);
    void *dx=NULL,*dw=NULL,*dy=NULL,*ds=NULL,*dg=NULL;
    if(!x||!w||!y||!copy)goto done;
    memset(x,0x6a,xb);memset(w,0,wb);
    for(unsigned t=0;t<m;++t)for(unsigned j=0;j<k;++j)
        x[(size_t)t*stride+j]=bf(ldexpf((float)((int)((t*17u+j*13u)%131u)-65)/37.f,(int)((t+j)%17u)-8));
    for(unsigned r=0;r<n;++r)for(unsigned j=0;j<k;++j) {
        unsigned char *row=w+(size_t)r*rb;
        const unsigned bits=(r*37u+j*19u)%16384u;
        if(type==LIE_GGUF_Q8_0) {
            unsigned char *block=row+(j/32u)*34u;
            if(!(j%32u)){const uint16_t scale=(uint16_t)(0x1400u+(r+j/32u)%8192u);memcpy(block,&scale,2);}
            ((int8_t *)(block+2))[j%32u]=(int8_t)((int)(bits%255u)-127);
        } else if(type==LIE_GGUF_Q4_0) {
            unsigned char *block=row+(j/32u)*18u;
            if(!(j%32u)){const uint16_t scale=(uint16_t)(0x1400u+(r+j/32u)%8192u+((r+j/32u)%2u?0x8000u:0));memcpy(block,&scale,2);}
            block[2+j%16u]|=(unsigned char)((bits%16u)<<(j%32u<16u?0u:4u));
        } else if(type==LIE_GGUF_F16) {
            const uint16_t h=(uint16_t)(0x1800u+bits+((r+j)%2u?0x8000u:0u));memcpy(row+(size_t)j*2u,&h,2);
        } else {
            const float v=ldexpf((float)((int)(bits%127u)-63)/41.f,(int)(bits%15u)-7);
            if(type==LIE_GGUF_F32)memcpy(row+(size_t)j*4u,&v,4);
            else {const uint16_t b=bf(v);memcpy(row+(size_t)j*2u,&b,2);}
        }
    }
    if(!good(cudaMalloc(&dx,xb),"x allocate")||!good(cudaMalloc(&dw,wb),"w allocate")||
       !good(cudaMalloc(&dy,ob),"y allocate")||!good(cudaMalloc(&ds,(size_t)z.scratch_bytes),"scratch allocate")||
       !good(cudaMalloc(&dg,4),"guard allocate")||
       !good(cudaMemcpyAsync(dx,x,xb,cudaMemcpyHostToDevice,stream),"x upload")||
       !good(cudaMemcpyAsync(dw,w,wb,cudaMemcpyHostToDevice,stream),"w upload")||
       !good(cudaMemsetAsync(dg,0,4,stream),"guard clear"))goto done;
    lie_cuda_ds4_dense_args a={.abi_version=LIE_CUDA_DS4_DENSE_ABI,.struct_bytes=sizeof(a),
        .m=m,.n=n,.k=k,.input_stride=stride,.weight_type=type,.precision=precision,
        .output_f32=f32,.stream=stream,.handle=handle,.x={dx,xb},.weights={dw,wb},
        .output={dy,ob},.scratch={ds,z.scratch_bytes},.guard={dg,4}};
    if(enqueue(&a,&e)!=LIE_OK){fprintf(stderr,"%s\n",e.message);goto done;}
    if(!good(cudaMemcpyAsync(y,dy,ob,cudaMemcpyDeviceToHost,stream),"result copy")||
       !good(cudaStreamSynchronize(stream),"projection completion"))goto done;
    /* Cover prefix/tail rows and the donor weight-tile seam, without a CPU
     * full-model forward or a duplicate GPU implementation of the kernel. */
    const unsigned ts[]={0,1,m/2u,m-1u};
    const unsigned rs[]={0,1,n/2u,n-1u,z.weight_tile<n?z.weight_tile-1u:n-1u,z.weight_tile<n?z.weight_tile:n-1u};
    for(unsigned ti=0;ti<4u;++ti)for(unsigned ri=0;ri<6u;++ri) {
        const unsigned t=ts[ti],r=rs[ri];double sum=0,absolute=0;
        for(unsigned j=0;j<k;++j) {
            double p=(double)fb(x[(size_t)t*stride+j])*weight(w+(size_t)r*rb,j,type);
            sum+=p;absolute+=fabs(p);
        }
        const size_t at=(size_t)t*n+r;
        const double actual=f32?((const float *)y)[at]:fb(((const uint16_t *)y)[at]);
        const double tolerance=2e-6*absolute+1e-6+(f32?0:0.004*fabs(sum));
        if(!isfinite(actual)||fabs(actual-sum)>tolerance) {
            fprintf(stderr,"DS4 prefill oracle mismatch type%u precision%u f32%u T%u N%u K%u at%u,%u: %.12g expected %.12g tolerance %.12g\n",
                type,precision,f32,m,n,k,t,r,actual,sum,tolerance);goto done;
        }
    }
    if(!good(cudaMemcpyAsync(copy,dx,xb,cudaMemcpyDeviceToHost,stream),"input copy")||
       !good(cudaStreamSynchronize(stream),"input retirement")||memcmp(copy,x,xb))goto done;
    if(!good(cudaMemcpyAsync(copy,dw,wb,cudaMemcpyDeviceToHost,stream),"weight copy")||
       !good(cudaStreamSynchronize(stream),"weight retirement")||memcmp(copy,w,wb))goto done;
    if(!good(cudaMemsetAsync(dy,0x42,ob,stream),"output sentinel")||
       !good(cudaMemsetAsync(dg,1,4,stream),"guard set"))goto done;
    if(enqueue(&a,&e)!=LIE_OK){fprintf(stderr,"%s\n",e.message);goto done;}
    if(!good(cudaMemcpyAsync(y,dy,ob,cudaMemcpyDeviceToHost,stream),"guarded copy")||
       !good(cudaStreamSynchronize(stream),"guarded completion"))goto done;
    for(size_t i=0;i<ob;++i)if(y[i]!=0x42u)goto done;
    ok=1;
done:
    if(!good(cudaStreamSynchronize(stream),"fixture retirement"))ok=0;
    if(dg&&!good(cudaFree(dg),"guard free"))ok=0;
    if(ds&&!good(cudaFree(ds),"scratch free"))ok=0;
    if(dy&&!good(cudaFree(dy),"y free"))ok=0;
    if(dw&&!good(cudaFree(dw),"w free"))ok=0;
    if(dx&&!good(cudaFree(dx),"x free"))ok=0;
    free(copy);free(y);free(w);free(x);return ok;
}
int main(void) {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    cudaStream_t stream=NULL;void *handle=NULL;lie_error e={0};unsigned count=0;
    if(!good(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream create"))return 1;
    int ok=lie_cuda_ds4_dense_handle_create(&handle,&e)==LIE_OK;
    const unsigned shapes[][4]={{32,65,320,LIE_GGUF_F16},{33,65,768,LIE_GGUF_F16},
        {32,3265,2560,LIE_GGUF_Q8_0},{33,67,70,LIE_GGUF_F32},
        {32,65,96,LIE_GGUF_BF16},{2048,65,320,LIE_GGUF_Q8_0},
        {32,6557,2560,LIE_GGUF_Q4_0},{2048,65,320,LIE_GGUF_Q4_0},
        {1,65,2560,LIE_GGUF_Q4_0},{2,65,2560,LIE_GGUF_Q4_0},
        {3,65,2560,LIE_GGUF_Q4_0},{4,65,2560,LIE_GGUF_Q4_0},
        {5,65,2560,LIE_GGUF_Q4_0},{8,65,2560,LIE_GGUF_Q4_0}};
    for(unsigned i=0;i<sizeof(shapes)/sizeof(shapes[0])&&ok;++i)
        for(unsigned precision=0;precision<(shapes[i][0]<=8u?1u:2u)&&ok;++precision)
            for(unsigned f32=0;f32<2u&&ok;++f32) {
                const unsigned *p=shapes[i];ok=one(handle,stream,p[0],p[1],p[2],p[3],precision,f32);++count;
            }
    if(lie_cuda_ds4_dense_handle_close(&handle,&e)!=LIE_OK)ok=0;
    if(!good(cudaStreamDestroy(stream),"stream destroy"))ok=0;
    if(!ok){fprintf(stderr,"DS4 prefill fixture failed: %s\n",e.message);return 1;}
    printf("{\"scope\":\"synthetic-ds4-dense-prefill\",\"cases\":%u,\"fp64_oracle\":true,\"guarded_output_preserved\":true,\"inputs_immutable\":true}\n",count);
    return 0;
}
