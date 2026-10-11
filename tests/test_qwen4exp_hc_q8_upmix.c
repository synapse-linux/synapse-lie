/* SPDX-License-Identifier: MIT */
/* GPU comparison: source Q8/F16 fused HC upmix vs separate projection/mix. */
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HIDDEN=2560, STREAMS=4, WIDE=HIDDEN*STREAMS, LOW=320 };
typedef struct { void *data; size_t bytes; } allocation;
static int cuda_ok(cudaError_t s, const char *where) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(s));return 0;
}
static int allocate(allocation *a,size_t bytes,const void *host) {
    a->bytes=bytes;
    if(!cuda_ok(cudaMalloc(&a->data,bytes),"cudaMalloc"))return 0;
    return !host||cuda_ok(cudaMemcpy(a->data,host,bytes,cudaMemcpyHostToDevice),"H2D");
}
static void release(allocation *a) {
    if(a->data)cudaFree(a->data);
    *a=(allocation){0};
}
static lie_cuda_span span(allocation a) {return (lie_cuda_span){a.data,a.bytes};}
static uint16_t bf16(float value) {
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    bits+=UINT32_C(0x7fff)+((bits>>16u)&1u);return (uint16_t)(bits>>16u);
}
static int equal(allocation a,allocation b,const char *name) {
    if(a.bytes!=b.bytes)return 0;
    uint16_t *x=malloc(a.bytes),*y=malloc(b.bytes);
    if(!x||!y){free(x);free(y);return 0;}
    int ok=cuda_ok(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost),"D2H fused")&&
        cuda_ok(cudaMemcpy(y,b.data,b.bytes,cudaMemcpyDeviceToHost),"D2H reference");
    if(ok)for(size_t i=0;i<a.bytes/2u;++i)if(x[i]!=y[i]) {
        fprintf(stderr,"HC upmix %s mismatch at %zu: %04x != %04x\n",
            name,i,(unsigned)x[i],(unsigned)y[i]);ok=0;break;
    }
    free(x);free(y);return ok;
}
static lie_status fused(const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    return a->up.type==LIE_GGUF_F16?
        lie_cuda_qwen4exp_hc_f16_upmix_kernel(a,e):
        lie_cuda_qwen4exp_hc_q8_upmix_kernel(a,e);
}
static int run_case(uint32_t type,uint32_t rows,uint16_t scale,uint32_t unaligned,
    uint32_t exceptional,cudaStream_t stream) {
    allocation x={0},normed={0},weights={0},up_fast={0},up_ref={0},mixed_fast={0},mixed_ref={0};
    const size_t weight_bytes=type==LIE_GGUF_F16?(size_t)WIDE*LOW*2u:
        (size_t)WIDE*(LOW/32u)*34u;
    const size_t offset=unaligned?2u:0u;
    uint8_t *hw=calloc(1u,weight_bytes+offset);
    uint16_t *hx=malloc((size_t)rows*LOW*2u),*hn=malloc((size_t)rows*WIDE*2u);
    int ok=0;
    if(!hw||!hx||!hn)goto done;
    if(type==LIE_GGUF_F16) {
        uint16_t *encoded=(uint16_t *)(hw+offset);
        for(uint32_t n=0;n<WIDE;++n)for(uint32_t k=0;k<LOW;++k)
            encoded[(size_t)n*LOW+k]=(uint16_t)((scale&0x7c00u)|
                ((n*79u+k*17u)%1024u)|(((n+k)%3u==0u)?0x8000u:0u));
        if(exceptional) {
            encoded[0]=0x7c00u; /* +infinity, first native N64 tile */
            encoded[64u*LOW+17u]=0xfc00u; /* -infinity, next tile */
            encoded[127u*LOW+31u]=0x7e00u; /* quiet NaN */
        }
    } else {
        for(uint32_t n=0;n<WIDE;++n)for(uint32_t block=0;block<LOW/32u;++block) {
            uint8_t *encoded=hw+offset+((size_t)n*(LOW/32u)+block)*34u;
            encoded[0]=(uint8_t)scale;encoded[1]=(uint8_t)(scale>>8u);
            for(uint32_t i=0;i<32u;++i)
                ((int8_t *)(encoded+2u))[i]=(int8_t)((int)((n*11u+block*3u+i*7u)%15u)-7);
        }
    }
    for(size_t i=0;i<(size_t)rows*LOW;++i)hx[i]=bf16((float)((int)(i%9u)-4)*0.125f);
    for(size_t i=0;i<(size_t)rows*WIDE;++i)hn[i]=bf16((float)((int)(i%23u)-11)*0.0625f);
    if(!allocate(&x,(size_t)rows*LOW*2u,hx)||
       !allocate(&normed,(size_t)rows*WIDE*2u,hn)||
       !allocate(&weights,weight_bytes+offset,hw)||
       !allocate(&up_fast,(size_t)rows*WIDE*2u,NULL)||
       !allocate(&up_ref,(size_t)rows*WIDE*2u,NULL)||
       !allocate(&mixed_fast,(size_t)rows*HIDDEN*2u,NULL)||
       !allocate(&mixed_ref,(size_t)rows*HIDDEN*2u,NULL))goto done;
    lie_cuda_qwen4exp_hc_readout_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,.struct_bytes=sizeof(a),
        .rows=rows,.stream=stream,.activations=span(x),.normed=span(normed),
        .up={.encoded={(uint8_t *)weights.data+offset,weight_bytes},
             .type=type,.rank=2,.dimensions={LOW,WIDE}},
        .up_output=span(up_fast),.mixed=span(mixed_fast)};
    lie_cuda_qwen4exp_hc_readout_args b=a;
    b.up_output=span(up_ref);b.mixed=span(mixed_ref);
    lie_error e={0};
    lie_status s=lie_cuda_qwen4exp_dense_mm_enqueue(&b.up,rows,LOW,
        b.activations,b.up_output,0u,stream,&e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_readout_mix_kernel(&b,&e);
    if(s==LIE_OK)s=fused(&a,&e);
    if(s!=LIE_OK){fprintf(stderr,"HC upmix enqueue: %s\n",e.message);goto done;}
    if(!cuda_ok(cudaStreamSynchronize(stream),"HC upmix synchronize"))goto done;
    if(!equal(up_fast,up_ref,"projection")||!equal(mixed_fast,mixed_ref,"mix"))goto done;
    /* Normal model execution omits the full intermediate; its output must
     * equal the same source-encoding projection and ordered reduction. */
    a.up_output=(lie_cuda_span){0};
    if(!cuda_ok(cudaMemsetAsync(mixed_fast.data,0xa5,mixed_fast.bytes,stream),"poison mix"))goto done;
    s=fused(&a,&e);
    if(s!=LIE_OK){fprintf(stderr,"HC compact upmix enqueue: %s\n",e.message);goto done;}
    if(!cuda_ok(cudaStreamSynchronize(stream),"HC compact upmix synchronize"))goto done;
    ok=equal(mixed_fast,mixed_ref,"compact mix");
done:
    if(!ok)fprintf(stderr,"HC upmix case failed: type=%u M=%u scale=%04x unaligned=%u exceptional=%u\n",
        type,rows,(unsigned)scale,unaligned,exceptional);
    cudaStreamSynchronize(stream);
    release(&x);release(&normed);release(&weights);release(&up_fast);release(&up_ref);
    release(&mixed_fast);release(&mixed_ref);free(hw);free(hx);free(hn);return ok;
}
int main(void) {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    cudaStream_t stream=NULL;
    if(!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream"))return 1;
    const uint32_t rows[]={1u,4u,16u,17u,33u,129u};
    int ok=1;
    for(size_t i=0;i<sizeof(rows)/sizeof(rows[0])&&ok;++i) {
        ok=run_case(LIE_GGUF_Q8_0,rows[i],0x3c00u,0u,0u,stream);
        if(ok)ok=run_case(LIE_GGUF_F16,rows[i],0x3c00u,0u,0u,stream);
    }
    if(ok)ok=run_case(LIE_GGUF_Q8_0,17u,0x3555u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_Q8_0,33u,0x3c00u,1u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,33u,0x3c00u,1u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,17u,0x0000u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,33u,0x3c00u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,2048u,0x3c00u,0u,0u,stream);
    const int synced=cuda_ok(cudaStreamSynchronize(stream),"final synchronize");
    const int destroyed=cuda_ok(cudaStreamDestroy(stream),"destroy stream");
    if(ok&&synced&&destroyed)
        puts("{\"scope\":\"synthetic-hc-source-upmix\",\"cases\":18,\"q8_f16_projection_mix_exact\":true,\"optional_intermediate_exact\":true}");
    return ok&&synced&&destroyed?0:1;
}
