/* SPDX-License-Identifier: MIT */
/* SP07 matched queue-time comparison; numeric acceptance is the Q8 fixture. */
#include "lie/cuda_q8_0_mm.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {uint32_t m,n,k;} shape;
static int good(cudaError_t code,const char *where) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(code));return 0;
}
static int launch(unsigned path,const lie_cuda_q8_0_mm_args *a,lie_error *e) {
    lie_cuda_q8_0_mm_args call=*a;
    if(path==0u)call.packed_codes=call.packed_scales=(lie_cuda_span){0};
    if(path==2u)call.packed_codes=call.packed_scales=(lie_cuda_span){0};
    lie_status st=path==2u?lie_cuda_q8_0_mm_k64_decode_enqueue(&call,e):
        lie_cuda_q8_0_mm_enqueue(&call,e);
    if(st==LIE_OK)return 1;
    fprintf(stderr,"Q8 path %u enqueue failed: %s\n",path,e->message);return 0;
}
static int time_path(unsigned path,const lie_cuda_q8_0_mm_args *a,float *median) {
    cudaEvent_t start=NULL,stop=NULL;
    lie_error e={0};float times[5];int ok=0;
    if(!good(cudaEventCreate(&start),"create start")||
       !good(cudaEventCreate(&stop),"create stop"))goto done;
    for(unsigned repeat=0;repeat<7u;++repeat) {
        if(!good(cudaEventRecord(start,(cudaStream_t)a->stream),"record start"))goto done;
        for(unsigned i=0;i<32u;++i)if(!launch(path,a,&e))goto done;
        if(!good(cudaEventRecord(stop,(cudaStream_t)a->stream),"record stop")||
           !good(cudaEventSynchronize(stop),"complete decode"))goto done;
        if(repeat>=2u) {
            float ms=0.f;
            if(!good(cudaEventElapsedTime(&ms,start,stop),"elapsed decode"))goto done;
            times[repeat-2u]=ms/32.f;
        }
    }
    for(unsigned i=1;i<5u;++i) {
        float x=times[i];unsigned j=i;
        while(j&&times[j-1u]>x) {times[j]=times[j-1u];--j;}
        times[j]=x;
    }
    *median=times[2];ok=1;
done:
    if(start)cudaEventDestroy(start);
    if(stop)cudaEventDestroy(stop);
    return ok;
}
static int one(shape s,cudaStream_t stream) {
    lie_error e={0};lie_cuda_q8_0_pack_sizes pack;
    uint64_t k32_bytes=0,k64_bytes=0;uint32_t k32_split=0,k64_split=0;
    if(lie_cuda_q8_0_pack_plan(s.n,s.k,&pack,&e)!=LIE_OK||
       lie_cuda_q8_0_mm_partial_bytes(s.m,s.n,s.k,&k32_bytes,&k32_split,&e)!=LIE_OK||
       lie_cuda_q8_0_mm_k64_decode_partial_bytes(s.m,s.n,s.k,&k64_bytes,&k64_split,&e)!=LIE_OK) {
        fprintf(stderr,"Q8 plan failed: %s\n",e.message);return 0;
    }
    const uint64_t raw_bytes=(uint64_t)s.n*(s.k/32u)*34u;
    const uint64_t loan=k32_bytes>k64_bytes?k32_bytes:k64_bytes;
    void *raw=NULL,*codes=NULL,*scales=NULL,*x=NULL,*out=NULL,*partials=NULL;
    int ok=0;float ms[3]={0};
    if(!good(cudaMalloc(&raw,(size_t)raw_bytes),"allocate raw")||
       !good(cudaMalloc(&codes,(size_t)pack.code_bytes),"allocate codes")||
       !good(cudaMalloc(&scales,(size_t)pack.scale_bytes),"allocate scales")||
       !good(cudaMalloc(&x,(size_t)s.m*s.k*2u),"allocate input")||
       !good(cudaMalloc(&out,(size_t)s.m*s.n*2u),"allocate output")||
       !good(cudaMalloc(&partials,(size_t)(loan?loan:4u)),"allocate partials")||
       !good(cudaMemsetAsync(raw,0,(size_t)raw_bytes,stream),"clear raw")||
       !good(cudaMemsetAsync(x,0,(size_t)s.m*s.k*2u,stream),"clear input"))goto done;
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes=sizeof(a),.m=s.m,.n=s.n,.k=s.k,.input_stride=s.k,
        .mode=LIE_CUDA_QMM_DECODE,.stream=stream,
        .x={x,(uint64_t)s.m*s.k*2u},.weights={raw,raw_bytes},
        .output={out,(uint64_t)s.m*s.n*2u},
        .partials={partials,loan?loan:4u},
        .packed_codes={codes,pack.code_bytes},
        .packed_scales={scales,pack.scale_bytes}};
    if(lie_cuda_q8_0_pack_enqueue(a.weights,s.n,s.k,a.packed_codes,
        a.packed_scales,stream,&e)!=LIE_OK) {
        fprintf(stderr,"Q8 pack failed: %s\n",e.message);goto done;
    }
    for(unsigned path=0;path<3u;++path)if(!time_path(path,&a,&ms[path]))goto done;
    printf("{\"m\":%u,\"n\":%u,\"k\":%u,\"k32_split\":%u,"
           "\"k64_split\":%u,\"packed_bytes\":%llu,"
           "\"k32_raw_ms\":%.6f,\"k32_packed_ms\":%.6f,\"k64_raw_ms\":%.6f}\n",
           s.m,s.n,s.k,k32_split,k64_split,
           (unsigned long long)(pack.code_bytes+pack.scale_bytes),
           ms[0],ms[1],ms[2]);
    ok=1;
done:
    if(raw)cudaFree(raw);
    if(codes)cudaFree(codes);
    if(scales)cudaFree(scales);
    if(x)cudaFree(x);
    if(out)cudaFree(out);
    if(partials)cudaFree(partials);
    return ok;
}
int main(int argc,char **argv) {
    int devices=0;
    if(!good(cudaGetDeviceCount(&devices),"query devices"))return 1;
    if(!devices)return 77;
    cudaStream_t stream=NULL;
    if(!good(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream"))return 1;
    const shape shapes[]={{1u,2560u,6144u},{16u,2560u,6144u},
        {64u,2560u,6144u},{1u,12288u,2560u},{16u,12288u,2560u},
        {1u,248320u,2560u}};
    int ok=1;
    const int head_only=argc==2&&strcmp(argv[1],"--head-only")==0;
    if(argc!=1&&!head_only)return 2;
    for(size_t i=head_only?sizeof(shapes)/sizeof(shapes[0])-1u:0u;
        i<sizeof(shapes)/sizeof(shapes[0])&&ok;++i)
        ok=one(shapes[i],stream);
    ok=good(cudaStreamDestroy(stream),"destroy stream")&&ok;
    return ok?0:1;
}
