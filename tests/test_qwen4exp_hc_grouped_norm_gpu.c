/* SPDX-License-Identifier: MIT */
/* GPU comparison: fused residual/norm against separate existing kernels. */
#include "cuda_qwen4exp_hc_internal.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "lie/cuda_hc.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H=2560, S=4, W=H*S, CHUNKS=H/256 };
typedef struct {void *data;size_t bytes;} allocation;
static int check(cudaError_t s) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(s));return 0;
}
static int alloc(allocation *a,size_t bytes,const void *host) {
    a->bytes=bytes;
    return check(cudaMalloc(&a->data,bytes))&&
        (!host||check(cudaMemcpy(a->data,host,bytes,cudaMemcpyHostToDevice)));
}
static lie_cuda_span span(allocation a) {return (lie_cuda_span){a.data,a.bytes};}
static uint16_t bf(float x) {
    uint32_t b;memcpy(&b,&x,4);b+=0x7fffu+((b>>16u)&1u);return (uint16_t)(b>>16u);
}
static float from_bf(uint16_t x) {
    uint32_t b=(uint32_t)x<<16u;float f;memcpy(&f,&b,4u);return f;
}
/* The decode fixture must distinguish retaining F32 down values from rounding
 * each slot to BF16. This is a fixture witness, not a CPU model forward. */
static int precision_witness(const float *experts,const float *weights,uint32_t rows) {
    for(uint32_t row=0;row<rows;++row)for(uint32_t d=0;d<H;++d) {
        float full=0.f,rounded=0.f;
        for(uint32_t route=0;route<11u;++route) {
            const float x=experts[((size_t)row*11u+route)*H+d];
            const float w=weights[(size_t)row*11u+route];
            full=fmaf(x,w,full);rounded=fmaf(from_bf(bf(x)),w,rounded);
        }
        if(bf(full)!=bf(rounded))return 1;
    }
    return 0;
}
static int equal(allocation a,allocation b,const char *name) {
    void *x=malloc(a.bytes),*y=malloc(b.bytes);int ok=0;
    if(x&&y&&a.bytes==b.bytes)ok=check(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost))&&
        check(cudaMemcpy(y,b.data,b.bytes,cudaMemcpyDeviceToHost))&&!memcmp(x,y,a.bytes);
    if(!ok)fprintf(stderr,"HC grouped/norm %s mismatch\n",name);
    free(x);free(y);return ok;
}
static int poisoned(allocation a) {
    uint8_t *x=malloc(a.bytes);int ok=0;
    if(x&&check(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost))) {
        ok=1;for(size_t i=0;i<a.bytes;++i)if(x[i]!=0xa5u){ok=0;break;}
    }
    free(x);return ok;
}
static int run(uint32_t rows,uint32_t type,uint32_t inplace,uint32_t expert_f32,
    size_t norm_offset,cudaStream_t stream) {
    allocation a[13]={{0}};int ok=0;
    /* H0,H1,O0,O1,P0,P1,N0,N1,experts,inject,norm,weights,logits and fault. */
    allocation fault={0};
    const size_t hbytes=(size_t)rows*W*2u,pbytes=(size_t)rows*CHUNKS*S*4u;
    const size_t nbytes=type==LIE_GGUF_F32?W*4u:type==LIE_GGUF_Q8_0?W/32u*34u:W*2u;
    const size_t expert_bytes=(size_t)rows*11u*H*(expert_f32?4u:2u);
    uint16_t *h=malloc(hbytes),*inject=malloc((size_t)rows*S*2u);
    void *experts=malloc(expert_bytes);
    uint8_t *norm=calloc(1u,nbytes);
    float *weights=malloc((size_t)rows*11u*4u),*logits=calloc((size_t)rows*513u,4u);
    if(!h||!experts||!inject||!norm||!weights||!logits)goto done;
    for(size_t i=0;i<hbytes/2u;++i)h[i]=bf((float)((int)(i%29u)-14)*.03125f);
    for(size_t i=0;i<(size_t)rows*11u*H;++i) {
        const float x=(float)((int)(i%37u)-18)*.09375f;
        if(expert_f32)((float *)experts)[i]=x+(float)((int)(i%11u)-5)*.00031f;
        else ((uint16_t *)experts)[i]=bf(x);
    }
    for(size_t i=0;i<(size_t)rows*11u;++i)weights[i]=(float)((int)(i%19u)-7)*.037f;
    if(expert_f32&&!precision_witness(experts,weights,rows)) {
        fputs("HC decode fixture lacks an F32 precision witness\n",stderr);goto done;
    }
    for(size_t i=0;i<rows;++i)logits[i*513u+512u]=(float)((int)(i%13u)-6)*.19f;
    for(size_t i=0;i<(size_t)rows*S;++i)inject[i]=bf((float)((int)(i%7u)-2)*.25f);
    for(size_t i=0;i<W;++i) {
        if(type==LIE_GGUF_F32)((float *)norm)[i]=.75f+(float)(i%5u)*.0625f;
        else if(type==LIE_GGUF_BF16)((uint16_t *)norm)[i]=bf(.75f+(float)(i%5u)*.0625f);
        else if(type==LIE_GGUF_F16)((uint16_t *)norm)[i]=(uint16_t)(0x3a00u+i%5u*64u);
        else {
            uint8_t *b=norm+i/32u*34u;b[0]=0;b[1]=0x34;
            ((int8_t *)(b+2u))[i%32u]=(int8_t)((int)(i%9u)-4);
        }
    }
    const uint32_t zero=0;
    if(!alloc(&a[0],hbytes,h)||!alloc(&a[1],hbytes,h)||!alloc(&a[2],hbytes,NULL)||
       !alloc(&a[3],hbytes,NULL)||!alloc(&a[4],pbytes,NULL)||!alloc(&a[5],pbytes,NULL)||
       !alloc(&a[6],hbytes,NULL)||!alloc(&a[7],hbytes,NULL)||
       !alloc(&a[8],expert_bytes,experts)||!alloc(&a[9],(size_t)rows*S*2u,inject)||
       !alloc(&a[10],nbytes+norm_offset,NULL)||!alloc(&a[11],(size_t)rows*11u*4u,weights)||
       !alloc(&a[12],(size_t)rows*513u*4u,logits)||!alloc(&fault,4u,&zero))goto done;
    void *norm_data=(uint8_t *)a[10].data+norm_offset;
    if(!check(cudaMemcpy(norm_data,norm,nbytes,cudaMemcpyHostToDevice)))goto done;
    lie_cuda_qwen4exp_hc_grouped_args x={.abi_version=LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI,
        .struct_bytes=sizeof(x),.mode=expert_f32?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,
        .rows=rows,.expert_output_f32=expert_f32,.stream=stream,.h=span(a[0]),
        .hout=span(a[inplace?0:2]),.pss=span(a[4]),.expert_outputs=span(a[8]),
        .inject=span(a[9]),.fault=span(fault),.route_weights=span(a[11]),.logits=span(a[12])};
    lie_cuda_qwen4exp_hc_grouped_args y=x;y.h=span(a[1]);y.hout=span(a[inplace?1:3]);y.pss=span(a[5]);
    lie_cuda_qwen4exp_hc_readout_args r={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
        .struct_bytes=sizeof(r),.rows=rows,.stream=stream,.epsilon=1.e-6f,
        .h=x.hout,.pss=x.pss,.normed=span(a[6]),
        .norm={.encoded={norm_data,nbytes},.type=type,.rank=2,.dimensions={H,S}}};
    lie_cuda_qwen4exp_hc_readout_args q=r;q.h=y.hout;q.pss=y.pss;q.normed=span(a[7]);
    lie_error e={0};lie_status s;
    /* Both phases compare against the qualified generic Spark implementation,
     * independently of the grouped/fused kernels under test. Deliberately
     * varied slot11 weights differ from sigmoid(logits[512]), so the prefill
     * cases reject recomputing shared gating in write-back. */
    lie_cuda_hc_writeback_args w={.abi_version=LIE_CUDA_HC_ABI,
        .struct_bytes=sizeof(w),.rows=rows,.dims=H,.streams=S,.mode=2u,
        .slots=11u,.y_f32=expert_f32,.stream=stream,.h=y.h,.hout=y.hout,.pss=y.pss,
        .inject=y.inject,.y=y.expert_outputs,.weights=y.route_weights};
    s=lie_cuda_hc_writeback_guard_enqueue(&w,y.fault,&e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_readout_normed_kernel(&q,&e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_grouped_kernel(&x,&e);
    if(s!=LIE_OK||!check(cudaStreamSynchronize(stream))||
       !equal(a[inplace?0:2],a[inplace?1:3],"plain residual")||
       !equal(a[4],a[5],"plain partial sums"))goto done;
    if(!check(cudaMemcpyAsync(x.h.data,h,hbytes,cudaMemcpyHostToDevice,stream)))goto done;
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_grouped_norm_kernel(&x,&r,&e);
    if(s!=LIE_OK){fprintf(stderr,"enqueue: %s\n",e.message);goto done;}
    if(!check(cudaStreamSynchronize(stream))||!equal(a[inplace?0:2],a[inplace?1:3],"residual")||
       !equal(a[4],a[5],"partial sums")||!equal(a[6],a[7],"normalized"))goto done;
    /* A sticky fault must suppress every output, including normalization. */
    const uint32_t one=1;
    if(!check(cudaMemcpyAsync(fault.data,&one,4u,cudaMemcpyHostToDevice,stream))||
       !check(cudaMemsetAsync(x.hout.data,0xa5,hbytes,stream))||
       !check(cudaMemsetAsync(x.pss.data,0xa5,pbytes,stream))||
       !check(cudaMemsetAsync(r.normed.data,0xa5,hbytes,stream)))goto done;
    if(lie_cuda_qwen4exp_hc_grouped_norm_kernel(&x,&r,&e)!=LIE_OK||
       !check(cudaStreamSynchronize(stream)))goto done;
    ok=poisoned(a[inplace?0:2])&&poisoned(a[4])&&poisoned(a[6]);
done:
    if(!ok)fprintf(stderr,"HC grouped/norm failed rows=%u type=%u inplace=%u expert_f32=%u norm_offset=%zu\n",
        rows,type,inplace,expert_f32,norm_offset);
    cudaStreamSynchronize(stream);
    for(size_t i=0;i<13u;++i)if(a[i].data)cudaFree(a[i].data);
    if(fault.data)cudaFree(fault.data);
    free(h);free(experts);free(inject);free(norm);free(weights);free(logits);return ok;
}
int main(void) {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    cudaStream_t stream=NULL;if(!check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return 1;
    const uint32_t types[]={LIE_GGUF_F32,LIE_GGUF_F16,LIE_GGUF_BF16,LIE_GGUF_Q8_0};
    const uint32_t rows[]={1u,17u,129u,2048u};int ok=1;
    for(size_t t=0;t<4u&&ok;++t)for(size_t r=0;r<4u&&ok;++r)
        for(uint32_t inplace=0;inplace<2u&&ok;++inplace)ok=run(rows[r],types[t],inplace,0u,0u,stream);
    // Naturally aligned gamma loans need not meet the vector-load alignment.
    for(size_t t=0;t<4u&&ok;++t)
        ok=run(2048u,types[t],1u,0u,types[t]==LIE_GGUF_F32?4u:2u,stream);
    for(size_t t=0;t<4u&&ok;++t)for(size_t r=0;r<2u&&ok;++r)
        for(uint32_t inplace=0;inplace<2u&&ok;++inplace)ok=run(rows[r],types[t],inplace,1u,0u,stream);
    const int sync=check(cudaStreamSynchronize(stream)),destroy=check(cudaStreamDestroy(stream));
    if(ok&&sync&&destroy)puts("{\"scope\":\"synthetic-hc-grouped-norm\",\"cases\":52,\"prefill_bf16_cases\":36,\"decode_f32_cases\":16,\"unaligned_gamma_cases\":4,\"both_phases_spark_reference\":true,\"plain_and_fused\":true,\"f32_precision_witness\":true,\"residual_pss_norm_exact\":true,\"sticky_fault\":true}");
    return ok&&sync&&destroy?0:1;
}
