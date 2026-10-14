/* SPDX-License-Identifier: MIT */
/* GPU comparison: source Q8/F16 fused HC upmix vs separate projection/mix. */
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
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
static float from_bf16(uint16_t value) {
    uint32_t bits=(uint32_t)value<<16u;float f;memcpy(&f,&bits,sizeof(f));return f;
}
/* Independent separate-matmul reference, with a BF16 error budget for the
 * DS4 reduction tree. Keep exact checks for the unchanged Tensor Core path. */
static int near(allocation a,allocation b,const char *name) {
    if(a.bytes!=b.bytes)return 0;
    uint16_t *x=malloc(a.bytes),*y=malloc(b.bytes);
    if(!x||!y){free(x);free(y);return 0;}
    int ok=cuda_ok(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost),"D2H DS4")&&
        cuda_ok(cudaMemcpy(y,b.data,b.bytes,cudaMemcpyDeviceToHost),"D2H reference");
    float max_abs=0.f;
    if(ok)for(size_t i=0;i<a.bytes/2u;++i) {
        const float actual=from_bf16(x[i]),expected=from_bf16(y[i]);
        if(isnan(actual)&&isnan(expected))continue;
        if(actual==expected)continue;
        const float diff=fabsf(actual-expected);
        /* Two BF16 ulps plus an absolute allowance near a cancelled result. */
        const float tolerance=(!strcmp(name,"projection")?0.00002f:0.001f)+
            fabsf(expected)*0.015625f;
        if(!isfinite(actual)||!isfinite(expected)||diff>tolerance) {
            fprintf(stderr,"DS4 HC %s mismatch %zu: %.9g != %.9g (limit %.9g)\n",
                name,i,(double)actual,(double)expected,(double)tolerance);
            ok=0;break;
        }
        if(diff>max_abs)max_abs=diff;
    }
    if(ok)printf("{\"hc_ds4_numeric\":\"%s\",\"elements\":%zu,\"max_abs\":%.9g}\n",
        name,a.bytes/2u,(double)max_abs);
    free(x);free(y);return ok;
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
static int ds4_prefill;
static int cohort_correctness;
static lie_status fused(const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    if(ds4_prefill&&a->mode==LIE_CUDA_QMM_PREFILL&&a->up.type==LIE_GGUF_F16)
        return lie_cuda_qwen4exp_hc_ds4_prefill_kernel(a,e);
    if(a->mode==LIE_CUDA_QMM_DECODE)
        return lie_cuda_qwen4exp_hc_ds4_upmix_kernel(a,e);
    return a->up.type==LIE_GGUF_F16?
        lie_cuda_qwen4exp_hc_f16_upmix_kernel(a,e):
        lie_cuda_qwen4exp_hc_q8_upmix_kernel(a,e);
}
static int run_case(uint32_t type,uint32_t rows,uint16_t scale,uint32_t unaligned,
    uint32_t exceptional,uint32_t ds4,cudaStream_t stream) {
    allocation scratch={0};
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
    if(!allocate(&scratch,(size_t)rows*1284u,NULL)||!allocate(&x,(size_t)rows*LOW*2u,hx)||
       !allocate(&normed,(size_t)rows*WIDE*2u,hn)||
       !allocate(&weights,weight_bytes+offset,hw)||
       !allocate(&up_fast,(size_t)rows*WIDE*2u,NULL)||
       !allocate(&up_ref,(size_t)rows*WIDE*2u,NULL)||
       !allocate(&mixed_fast,(size_t)rows*HIDDEN*2u,NULL)||
       !allocate(&mixed_ref,(size_t)rows*HIDDEN*2u,NULL))goto done;
    lie_cuda_qwen4exp_hc_readout_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,.struct_bytes=sizeof(a),
        .rows=rows,.mode=ds4?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,
        .stream=stream,.q8_partials=span(scratch),.activations=span(x),.normed=span(normed),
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
    if(ds4||ds4_prefill) {
        if(!near(up_fast,up_ref,"projection")||!near(mixed_fast,mixed_ref,"mix"))goto done;
    } else if(!equal(up_fast,up_ref,"projection")||!equal(mixed_fast,mixed_ref,"mix"))goto done;
    /* Normal model execution omits the full intermediate; its output must
     * equal the same source-encoding projection and ordered reduction. */
    a.up_output=(lie_cuda_span){0};
    if(!cuda_ok(cudaMemsetAsync(mixed_fast.data,0xa5,mixed_fast.bytes,stream),"poison mix"))goto done;
    s=fused(&a,&e);
    if(s!=LIE_OK){fprintf(stderr,"HC compact upmix enqueue: %s\n",e.message);goto done;}
    if(!cuda_ok(cudaStreamSynchronize(stream),"HC compact upmix synchronize"))goto done;
    ok=(ds4||ds4_prefill)?near(mixed_fast,mixed_ref,"compact mix"):equal(mixed_fast,mixed_ref,"compact mix");
    if(ok&&ds4&&!cohort_correctness&&!unaligned&&!exceptional&&scale==0x3c00u) {
        cudaEvent_t start=NULL,stop=NULL;
        float elapsed[4]={0.f};
        ok=cuda_ok(cudaEventCreate(&start),"timer create")&&
           cuda_ok(cudaEventCreate(&stop),"timer create");
        for(unsigned pass=0;pass<4u&&ok;++pass) {
            a.mode=(pass&1u)?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL;
            for(unsigned i=0;i<8u&&ok;++i)ok=fused(&a,&e)==LIE_OK;
            if(ok)ok=cuda_ok(cudaEventRecord(start,stream),"timer start");
            for(unsigned i=0;i<256u&&ok;++i)ok=fused(&a,&e)==LIE_OK;
            if(ok)ok=cuda_ok(cudaEventRecord(stop,stream),"timer stop")&&
                cuda_ok(cudaEventSynchronize(stop),"timer synchronize")&&
                cuda_ok(cudaEventElapsedTime(&elapsed[pass],start,stop),"timer elapsed");
        }
        if(start)cudaEventDestroy(start);
        if(stop)cudaEventDestroy(stop);
        if(ok)printf("{\"hc_ds4_timing\":{\"type\":%u,\"calls\":256,\"tensorcore_ms\":[%.6f,%.6f],\"ds4_ms\":[%.6f,%.6f]}}\n",
            type,elapsed[0],elapsed[2],elapsed[1],elapsed[3]);
    }
done:
    if(!ok)fprintf(stderr,"HC upmix case failed: type=%u M=%u scale=%04x unaligned=%u exceptional=%u\n",
        type,rows,(unsigned)scale,unaligned,exceptional);
    cudaStreamSynchronize(stream);
    release(&scratch);release(&x);release(&normed);release(&weights);release(&up_fast);release(&up_ref);
    release(&mixed_fast);release(&mixed_ref);free(hw);free(hx);free(hn);return ok;
}
int main(int argc,char **argv) {
    ds4_prefill=argc==2&&!strcmp(argv[1],"--ds4-prefill");
    cohort_correctness=argc==2&&!strcmp(argv[1],"--cohort-correctness");
    if(argc!=1&&!ds4_prefill&&!cohort_correctness)return 2;
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    cudaStream_t stream=NULL;
    if(!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream"))return 1;
    if(cohort_correctness) {
        int ok=1;const unsigned rows[]={2u,4u,8u};
        for(unsigned i=0;i<3u&&ok;++i)
            ok=run_case(LIE_GGUF_F16,rows[i],0x3555u,0u,0u,1u,stream)&&
                run_case(LIE_GGUF_Q8_0,rows[i],0x3555u,0u,0u,1u,stream);
        int synced=cuda_ok(cudaStreamSynchronize(stream),"cohort synchronize");
        int closed=cuda_ok(cudaStreamDestroy(stream),"close stream");
        if(ok&&synced&&closed)puts("{\"scope\":\"ds4-hc-cohort\",\"cases\":6,\"compact_and_materialized\":true}");
        return ok&&synced&&closed?0:1;
    }
    if(ds4_prefill) {
        int ok=1;const unsigned cases[]={17u,65u,2048u};
        for(unsigned i=0;i<3u&&ok;++i)
            ok=run_case(LIE_GGUF_F16,cases[i],0x3555u,0u,0u,0u,stream);
        int synced=cuda_ok(cudaStreamSynchronize(stream),"final synchronize");
        int closed=cuda_ok(cudaStreamDestroy(stream),"close stream");
        if(ok&&synced&&closed)puts("{\"scope\":\"ds4-half-components-hc-prefill\",\"cases\":3,\"compact_and_materialized\":true}");
        return ok&&synced&&closed?0:1;
    }
    const uint32_t rows[]={1u,4u,16u,17u,33u,129u};
    int ok=1;
    for(size_t i=0;i<sizeof(rows)/sizeof(rows[0])&&ok;++i) {
        ok=run_case(LIE_GGUF_Q8_0,rows[i],0x3c00u,0u,0u,0u,stream);
        if(ok)ok=run_case(LIE_GGUF_F16,rows[i],0x3c00u,0u,0u,0u,stream);
    }
    if(ok)ok=run_case(LIE_GGUF_Q8_0,17u,0x3555u,0u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_Q8_0,33u,0x3c00u,1u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,33u,0x3c00u,1u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,17u,0x0000u,0u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,33u,0x3c00u,0u,1u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,2048u,0x3c00u,0u,0u,0u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,1u,0x3c00u,0u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_Q8_0,1u,0x3c00u,0u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,1u,0x3555u,1u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_Q8_0,1u,0x3555u,1u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,1u,0x0000u,0u,0u,1u,stream);
    if(ok)ok=run_case(LIE_GGUF_F16,1u,0x3c00u,0u,1u,1u,stream);
    const int synced=cuda_ok(cudaStreamSynchronize(stream),"final synchronize");
    const int destroyed=cuda_ok(cudaStreamDestroy(stream),"destroy stream");
    if(ok&&synced&&destroyed)
        puts("{\"scope\":\"synthetic-hc-source-upmix\",\"tensorcore_exact_cases\":18,\"ds4_decode_numeric_cases\":6,\"optional_intermediate_checked\":true}");
    return ok&&synced&&destroyed?0:1;
}
