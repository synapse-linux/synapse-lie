/* SPDX-License-Identifier: MIT */
/* GPU cluster vs independent buffered-reduction execution; no CPU forward. */
#include "cuda_spark_cluster_test.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Q8=0,F16=1,F32=2,N=67 };
static unsigned cases,cluster_cases,buffered_cases,capture_replays;
static int check(cudaError_t status,const char *where) {
    if(status==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(status));return 0;
}
static uint32_t mix(uint32_t x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
static uint16_t bf16(float f) {
    uint32_t u;memcpy(&u,&f,4);u+=0x7fffu+((u>>16)&1u);return (uint16_t)(u>>16);
}

static int run(unsigned type,unsigned rows,unsigned k,unsigned odd,
    unsigned out_f32,unsigned exceptional,unsigned guarded,cudaStream_t stream) {
    const unsigned stride=k+odd;
    const size_t xb=(size_t)rows*stride*2u;
    const size_t wb=type==Q8?(size_t)N*(k/32u)*34u:(size_t)N*k*(type==F16?2u:4u);
    const size_t yb=(size_t)rows*N*(out_f32?4u:2u);
    uint16_t *hx=calloc(1,xb);unsigned char *hw=calloc(1,wb);
    unsigned char *hy=malloc(yb),*href=malloc(yb),*hp=NULL;
    void *dx=NULL,*dw=NULL,*dy=NULL,*dref=NULL,*dp=NULL,*dpref=NULL,*dg=NULL;
    cudaGraph_t graph=NULL;cudaGraphExec_t executable=NULL;
    uint64_t pb=0;unsigned split=0;lie_error error={0};int ok=0;
    lie_cuda_q8_0_mm_args q={0};lie_cuda_qwen4exp_scalar_mm_args a={0};
    if(!hx||!hw||!hy||!href)goto done;
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<k;++c)
        hx[(size_t)r*stride+c]=bf16(exceptional?(c==k-1u?ldexpf(1.f,120):0.f):
            (float)((int)(mix(r*179u+c)%2047u)-1023)/127.f);
    if(type==Q8) {
        const uint16_t scales[]={0x3555u,0x3c00u,0x2bbbu};
        for(unsigned r=0;r<N;++r)for(unsigned b=0;b<k/32u;++b) {
            unsigned char *block=hw+((size_t)r*(k/32u)+b)*34u;
            uint16_t scale=scales[(r+b)%3u];memcpy(block,&scale,2);
            for(unsigned c=0;c<32u;++c)
                ((int8_t*)(block+2u))[c]=(int8_t)((int)(mix(r*31u+b*37u+c)%255u)-127);
        }
    } else for(unsigned r=0;r<N;++r)for(unsigned c=0;c<k;++c) {
        const size_t at=(size_t)r*k+c;const uint32_t v=mix(r*197u+c);
        if(type==F16)((uint16_t*)hw)[at]=(uint16_t)(0x3555u+v%700u)|((v&1u)?0x8000u:0u);
        else ((float*)hw)[at]=exceptional?(c==k-1u?ldexpf(1.f,-140):0.f):
            (float)((int)(v%131071u)-65535)/9973.f;
    }
    if(type==Q8) {
        if(lie_cuda_q8_0_mm_partial_bytes(rows,N,k,&pb,&split,&error)!=LIE_OK)goto done;
    } else if(lie_cuda_qwen4exp_scalar_mm_partial_bytes(rows,N,k,&pb,&split,&error)!=LIE_OK)goto done;
    if(!pb||split<=1u)goto done;
    hp=malloc((size_t)pb);if(!hp)goto done;
    if(!check(cudaMalloc(&dx,xb),"x")||!check(cudaMalloc(&dw,wb),"weights")||
       !check(cudaMalloc(&dy,yb),"automatic output")||!check(cudaMalloc(&dref,yb),"buffered output")||
       !check(cudaMalloc(&dp,(size_t)pb),"automatic scratch")||
       !check(cudaMalloc(&dpref,(size_t)pb),"buffered scratch")||
       !check(cudaMalloc(&dg,4u),"guard"))goto done;
    if(!check(cudaMemcpy(dx,hx,xb,cudaMemcpyHostToDevice),"input upload")||
       !check(cudaMemcpy(dw,hw,wb,cudaMemcpyHostToDevice),"weight upload")||
       !check(cudaMemcpy(dg,&guarded,4u,cudaMemcpyHostToDevice),"guard upload")||
       !check(cudaMemsetAsync(dp,0xc7,(size_t)pb,stream),"scratch poison")||
       !check(cudaMemsetAsync(dy,0xa5,yb,stream),"output poison")||
       !check(cudaMemsetAsync(dref,0xa5,yb,stream),"reference poison"))goto done;
    if(type==Q8) {
        q=(lie_cuda_q8_0_mm_args){.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(q),
            .m=rows,.n=N,.k=k,.input_stride=stride,.output_f32=out_f32,.stream=stream,
            .x={dx,xb},.weights={dw,wb},.output={dy,yb},.partials={dp,pb}};
        const lie_cuda_span guard={dg,4};
        if(lie_cuda_q8_0_mm_guarded_enqueue(&q,guard,&error)!=LIE_OK)goto done;
        q.output=(lie_cuda_span){dref,yb};q.partials=(lie_cuda_span){dpref,pb};
        if(lie_test_q8_0_mm_buffered_enqueue(&q,guard,&error)!=LIE_OK)goto done;
        q.output=(lie_cuda_span){dy,yb};q.partials=(lie_cuda_span){dp,pb};
    } else {
        a=(lie_cuda_qwen4exp_scalar_mm_args){.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
            .struct_bytes=sizeof(a),.m=rows,.n=N,.k=k,.input_stride=stride,
            .weight_type=type==F16?LIE_GGUF_F16:LIE_GGUF_F32,.output_f32=out_f32,.stream=stream,
            .x={dx,xb},.weights={dw,wb},.output={dy,yb},.partials={dp,pb}};
        if(lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&error)!=LIE_OK)goto done;
        a.output=(lie_cuda_span){dref,yb};a.partials=(lie_cuda_span){dpref,pb};
        if(lie_test_native_mm_buffered_enqueue(&a,&error)!=LIE_OK)goto done;
        a.output=(lie_cuda_span){dy,yb};a.partials=(lie_cuda_span){dp,pb};
    }
    if(!check(cudaStreamSynchronize(stream),"execution")||
       !check(cudaMemcpy(hy,dy,yb,cudaMemcpyDeviceToHost),"automatic download")||
       !check(cudaMemcpy(href,dref,yb,cudaMemcpyDeviceToHost),"buffered download")||
       !check(cudaMemcpy(hp,dp,(size_t)pb,cudaMemcpyDeviceToHost),"scratch download"))goto done;
    if(memcmp(hy,href,yb)) {fprintf(stderr,"Cluster/buffered bitwise mismatch\n");goto done;}
    const int cluster=(type==Q8||rows<=128u)&&split<=8u;
    if(cluster)for(size_t i=0;i<(size_t)pb;++i)
        if(hp[i]!=0xc7u) {fprintf(stderr,"Eligible cluster wrote global partials\n");goto done;}
    if(guarded)for(size_t i=0;i<yb;++i)if(hy[i]!=0xa5u)goto done;
    if(exceptional)for(size_t i=0;i<(size_t)rows*N;++i) {
        const float expected=ldexpf(1.f,-20);
        if(out_f32) {if(((float*)hy)[i]!=expected)goto done;}
        else if(((uint16_t*)hy)[i]!=bf16(expected))goto done;
    }
    if(cluster&&rows==17u&&split==8u&&!odd&&out_f32&&!exceptional&&!guarded) {
        if(!check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal),"capture begin"))goto done;
        const lie_status status=type==Q8?lie_cuda_q8_0_mm_guarded_enqueue(&q,(lie_cuda_span){dg,4},&error):
            lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&error);
        const cudaError_t end=cudaStreamEndCapture(stream,&graph);
        if(status!=LIE_OK||!check(end,"capture end")||
           !check(cudaGraphInstantiateWithFlags(&executable,graph,0u),"graph instantiate"))goto done;
        for(unsigned i=0;i<2;++i) {
            if(!check(cudaGraphLaunch(executable,stream),"graph launch"))goto done;
            ++capture_replays;
        }
        if(!check(cudaStreamSynchronize(stream),"graph completion")||
           !check(cudaMemcpy(hy,dy,yb,cudaMemcpyDeviceToHost),"graph download")||memcmp(hy,href,yb))goto done;
    }
    ++cases;if(cluster)++cluster_cases;else ++buffered_cases;ok=1;
done:
    if(!ok)fprintf(stderr,"type=%u M=%u K=%u stride=%u split=%u F32=%u exceptional=%u guard=%u: %s\n",
        type,rows,k,stride,split,out_f32,exceptional,guarded,error.message);
    if(executable)cudaGraphExecDestroy(executable);
    if(graph)cudaGraphDestroy(graph);
    cudaFree(dx);cudaFree(dw);cudaFree(dy);cudaFree(dref);cudaFree(dp);cudaFree(dpref);cudaFree(dg);
    free(hx);free(hw);free(hy);free(href);free(hp);return ok;
}

int main(void) {
    int device=0,cluster=0;
    if(!check(cudaGetDevice(&device),"device")||
       !check(cudaDeviceGetAttribute(&cluster,cudaDevAttrClusterLaunch,device),"cluster support")||!cluster)return 77;
    cudaStream_t stream=NULL;if(!check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream"))return 1;
    int ok=1;
    for(unsigned t=Q8;t<=F32&&ok;++t)for(unsigned sk=2;sk<=8&&ok;sk*=2)
        for(unsigned m=1;m<=17&&ok;m+=16)for(unsigned f=0;f<2&&ok;++f)
            for(unsigned odd=0;odd<2&&ok;++odd)ok=run(t,m,sk*(t==Q8?256u:64u),odd,f,0,0,stream);
    for(unsigned sk=2;sk<=8&&ok;sk*=2)for(unsigned m=1;m<=17&&ok;m+=16)
        for(unsigned f=0;f<2&&ok;++f)ok=run(F32,m,sk*64u,0,f,1,0,stream);
    for(unsigned t=Q8;t<=F32&&ok;++t)for(unsigned sk=16;sk<=32&&ok;sk*=2)
        for(unsigned f=0;f<2&&ok;++f)ok=run(t,1,sk*(t==Q8?256u:64u),0,f,0,0,stream);
    for(unsigned t=Q8;t<=F32&&ok;++t)for(unsigned f=0;f<2&&ok;++f)
        ok=run(t,129,t==Q8?512u:256u,0,f,0,0,stream);
    for(unsigned f=0;f<2&&ok;++f)ok=run(Q8,17,2048,0,f,0,1,stream);
    const int synced=check(cudaStreamSynchronize(stream),"final completion");
    const int closed=check(cudaStreamDestroy(stream),"stream close");
    if(ok&&synced&&closed)printf("{\"scope\":\"synthetic-spark-cluster\",\"cases\":%u,\"cluster_cases\":%u,\"buffered_fallback_cases\":%u,\"graph_replays\":%u,\"bitwise_exact\":true,\"asymmetric_exceptional_slice\":true,\"guard_preserved\":true}\n",
        cases,cluster_cases,buffered_cases,capture_replays);
    return ok&&synced&&closed?0:1;
}
