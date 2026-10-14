/* SPDX-License-Identifier: MIT */
/* Original F16/F32 DS4 import: double oracle, loan preservation, graph replay. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int good(cudaError_t c,const char *at) {
    if(c==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",at,cudaGetErrorString(c));return 0;
}
static uint16_t bf(float x) {
    uint32_t u;memcpy(&u,&x,4);u+=0x7fffu+((u>>16u)&1u);return (uint16_t)(u>>16u);
}
static float fb(uint16_t x) {
    uint32_t u=(uint32_t)x<<16u;float f;memcpy(&f,&u,4);return f;
}
static double hf(uint16_t x) {
    unsigned e=(x>>10)&31u;
    double f=e?ldexp(1.+(x&1023u)/1024.,(int)e-15):ldexp(x&1023u,-24);
    return x&0x8000u?-f:f;
}
static int prefill;
static int launch(const lie_cuda_qwen4exp_scalar_mm_args *a,int source) {
    lie_error e={0};lie_status s=source?(prefill?lie_cuda_qwen4exp_scalar_mm_ds4_prefill_enqueue(a,&e):
        lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(a,&e)):
        lie_cuda_qwen4exp_scalar_mm_enqueue(a,&e);
    if(s==LIE_OK)return 1;
    fprintf(stderr,"native enqueue: %s\n",e.message);return 0;
}
static int one(unsigned m,unsigned n,unsigned k,unsigned xs,unsigned type,unsigned f32,
               unsigned offset,cudaStream_t stream) {
    const size_t xb=(size_t)m*xs*2u,wb=(size_t)n*k*(type==LIE_GGUF_F32?4u:2u);
    const size_t ob=(size_t)m*n*(f32?4u:2u);
    uint16_t *hx=malloc(xb);void *hw=malloc(wb),*ho=malloc(ob),*hg=malloc(ob);
    void *dx=NULL,*dw=NULL,*dy=NULL,*dp=NULL;
    cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;cudaEvent_t start=NULL,end=NULL;
    uint64_t pb=0;uint32_t split=0;lie_error err={0};int ok=0;double error=0;
    if(!hx||!hw||!ho||!hg)goto done;
    for(size_t i=0;i<(size_t)m*xs;++i)hx[i]=bf(((int)((i*97u+i/31u)%511u)-255)/263.f);
    for(size_t i=0;i<(size_t)n*k;++i) {
        if(type==LIE_GGUF_F32)((float *)hw)[i]=((int)((i*73u+i/17u)%509u)-254)*.001037f+.000013f;
        else ((uint16_t *)hw)[i]=(uint16_t)((0x2555u+(i*37u)%1535u)|(i%3u?0u:0x8000u));
    }
    if(lie_cuda_qwen4exp_scalar_mm_partial_bytes(m,n,k,&pb,&split,&err)!=LIE_OK)goto done;
    if(!pb)pb=4u;
    if(!good(cudaMalloc(&dx,xb+offset),"x")||!good(cudaMalloc(&dw,wb+offset),"w")||
       !good(cudaMalloc(&dy,ob),"y")||!good(cudaMalloc(&dp,pb),"partials")||
       !good(cudaMemcpy((char *)dx+offset,hx,xb,cudaMemcpyHostToDevice),"upload x")||
       !good(cudaMemcpy((char *)dw+offset,hw,wb,cudaMemcpyHostToDevice),"upload w")||
       !good(cudaMemsetAsync(dp,0xa5,pb,stream),"poison partials"))goto done;
    lie_cuda_qwen4exp_scalar_mm_args a={.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
        .struct_bytes=sizeof(a),.m=m,.n=n,.k=k,.input_stride=xs,.weight_type=type,
        .output_f32=f32,.stream=stream,.x={(char *)dx+offset,xb},
        .weights={(char *)dw+offset,wb},.output={dy,ob},.partials={dp,pb}};
    if(!launch(&a,1)||!good(cudaStreamSynchronize(stream),"complete")||
       !good(cudaMemcpy(ho,dy,ob,cudaMemcpyDeviceToHost),"download"))goto done;
    /* Exhaust small tails; sample deterministic boundary/interior rows for
     * full2048 tiles to keep the independent FP64 reference bounded. */
    for(unsigned t=0;t<m;++t)for(unsigned r=0;r<n;++r) {
        if(m>=2048u&&t>1u&&t+2u<m&&t%127u)continue;
        if(m>=2048u&&r>1u&&r+2u<n&&r%31u)continue;
        double sum=0,ab=0;
        for(unsigned i=0;i<k;++i) {
            const size_t at=(size_t)r*k+i;
            const double w=type==LIE_GGUF_F32?((float *)hw)[at]:hf(((uint16_t *)hw)[at]);
            const double v=fb(hx[(size_t)t*xs+i])*w;sum+=v;ab+=fabs(v);
        }
        const double ops=prefill?k+32u:(k+31u)/32u+32u,u=0x1p-24;
        const double bound=ab*ops*u/(1.-ops*u)+1e-9;
        const double lo=f32?sum-bound:fb(bf((float)(sum-bound)));
        const double hi=f32?sum+bound:fb(bf((float)(sum+bound)));
        const size_t at=(size_t)t*n+r;
        const double v=f32?((float *)ho)[at]:fb(((uint16_t *)ho)[at]);
        if(!isfinite(v)||v<lo||v>hi) {
            fprintf(stderr,"native oracle type%u M%u N%u K%u row%u col%u: %.9g vs %.12g bound %.6g\n",type,m,n,k,t,r,v,sum,bound);goto done;
        }
        if(fabs(v-sum)>error)error=fabs(v-sum);
    }
    uint8_t *scratch=malloc(pb);if(!scratch)goto done;
    int untouched=good(cudaMemcpy(scratch,dp,pb,cudaMemcpyDeviceToHost),"partials download");
    for(size_t i=0;i<pb&&untouched;++i)untouched=scratch[i]==0xa5;
    free(scratch);if(!untouched){fputs("DS4 wrote unused partials\n",stderr);goto done;}
    if(!good(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture"))goto done;
    int launched=launch(&a,1);
    if(!good(cudaStreamEndCapture(stream,&graph),"end capture")||!launched||
       !good(cudaGraphInstantiate(&exec,graph,0),"instantiate")||
       !good(cudaGraphLaunch(exec,stream),"graph launch")||
       !good(cudaStreamSynchronize(stream),"graph complete")||
       !good(cudaMemcpy(hg,dy,ob,cudaMemcpyDeviceToHost),"graph output")||memcmp(ho,hg,ob))goto done;
    const int timed=!prefill&&m==1u&&!offset&&((n==96u&&!f32)||(n==512u&&f32)||(n==320u&&f32));
    float ms[4]={0};
    if(timed) {
        if(!good(cudaEventCreate(&start),"timer")||!good(cudaEventCreate(&end),"timer"))goto done;
        for(unsigned pass=0;pass<4u;++pass) {
            for(unsigned i=0;i<4u;++i)if(!launch(&a,pass&1u))goto done;
            if(!good(cudaEventRecord(start,stream),"start"))goto done;
            for(unsigned i=0;i<64u;++i)if(!launch(&a,pass&1u))goto done;
            if(!good(cudaEventRecord(end,stream),"stop")||!good(cudaEventSynchronize(end),"wait")||
               !good(cudaEventElapsedTime(&ms[pass],start,end),"elapsed"))goto done;
        }
    }
    printf("{\"m\":%u,\"n\":%u,\"k\":%u,\"stride\":%u,\"type\":%u,\"f32\":%u,\"offset\":%u,\"max_abs_error\":%.9g,\"graph_exact\":true,\"unused_partials_untouched\":true,\"timed_calls\":%u,\"spark_ms\":[%.6f,%.6f],\"ds4_ms\":[%.6f,%.6f]}\n",m,n,k,xs,type,f32,offset,error,timed?64u:0u,ms[0],ms[2],ms[1],ms[3]);
    ok=1;
done:
    if(start)cudaEventDestroy(start);
    if(end)cudaEventDestroy(end);
    if(exec)cudaGraphExecDestroy(exec);
    if(graph)cudaGraphDestroy(graph);
    if(dx)cudaFree(dx);
    if(dw)cudaFree(dw);
    if(dy)cudaFree(dy);
    if(dp)cudaFree(dp);
    free(hx);free(hw);free(ho);free(hg);return ok;
}
int main(int argc,char **argv) {
    prefill=argc==2&&!strcmp(argv[1],"--prefill");
    if(argc!=1&&!prefill)return 2;
    int devices=0;if(!good(cudaGetDeviceCount(&devices),"devices"))return 1;
    if(!devices)return 77;
    cudaStream_t stream=NULL;if(!good(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream"))return 1;
    const unsigned shapes[][6]={{1,96,2560,2560,0,0},{1,512,2560,2560,0,0},
        {1,320,10240,10240,1,0},{2,67,256,256,0,0},{3,67,256,256,1,0},
        {8,31,70,71,1,2},{3,7,4096,4096,1,0},{8,67,256,257,0,4}};
    int ok=1;
    for(unsigned i=0;i<sizeof(shapes)/sizeof(shapes[0])&&ok;++i)
        for(unsigned f=0;f<2u&&ok;++f) {
            const unsigned *s=shapes[i];ok=one(s[0],s[1],s[2],s[3],s[4],f,s[5],stream);
        }
    if(prefill) {
        const unsigned cases[][6]={{17,67,70,73,0,4},{33,65,256,256,1,2},
            {129,96,320,320,1,0},{2048,96,2560,2560,0,0},
            {2048,512,2560,2560,0,0},{2048,320,10240,10240,1,0}};
        for(unsigned i=0;i<sizeof(cases)/sizeof(cases[0])&&ok;++i)
            for(unsigned f=0;f<2u&&ok;++f) {
                const unsigned *s=cases[i];ok=one(s[0],s[1],s[2],s[3],s[4],f,s[5],stream);
            }
    }
    ok=good(cudaStreamDestroy(stream),"close stream")&&ok;return ok?0:1;
}
