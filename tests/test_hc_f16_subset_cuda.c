/* SPDX-License-Identifier: MIT */
/* New exact-subset operands only. References are generated once, then reused
 * by every candidate process. Analytical sparse checks are not model forward. */
#include "cuda_hc_f16_subset_internal.h"
#include "cuda_hc_f16_subset_prefill_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { M=2048,N=320,K=10240,GUARD=64,CASES=4,REPEATS=6,GRAPH_STEPS=16 };
typedef struct { void *base;lie_cuda_span view; } guarded;
typedef lie_status (*submit_fn)(const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
#define REQUIRE(v) do {if(!(v)){fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#v);exit(1);}}while(0)
#define CUDA(v) do {cudaError_t code_=(v);if(code_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#v,cudaGetErrorString(code_));exit(1);}}while(0)
static uint32_t mix(uint32_t x) {x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
static float bf(uint16_t h) {uint32_t bits=(uint32_t)h<<16;float f;memcpy(&f,&bits,4);return f;}
static double hf(uint16_t h) {
    unsigned e=(h>>10)&31u,f=h&1023u;
    double x=e?ldexp(1.+(double)f/1024.,(int)e-15):ldexp((double)f,-24);
    return h&0x8000u?-x:x;
}
static unsigned position(unsigned col,unsigned term) {
    return (term<2u?0u:K/2u)+(col*(term<2u?17u:31u)+3u+term*127u)%(K/2u);
}
static uint16_t sparse_weight(unsigned col,unsigned term) {
    static const uint16_t weights[]={0x3558u,0x3c00u,0x0400u,0xbc00u};
    return (uint16_t)(weights[term]^(col&1u?0x8000u:0u));
}
static void operands(unsigned test,uint16_t *x,uint16_t *w) {
    for(unsigned row=0;row<M;++row)for(unsigned k=0;k<K;++k) {
        uint32_t h=mix(row*673u+k*71u+123u);
        x[(size_t)row*K+k]=(uint16_t)((h&0x807fu)|((123u+(h>>9)%5u)<<7));
    }
    if(test==0u) {
        memset(w,0,(size_t)N*K*2u);
        for(unsigned n=0;n<N;++n)for(unsigned t=0;t<4u;++t)
            w[(size_t)n*K+position(n,t)]=sparse_weight(n,t);
    } else for(unsigned n=0;n<N;++n)for(unsigned k=0;k<K;++k) {
        const uint32_t h=mix(n*897u+k*167u+27u);
        uint16_t v=(uint16_t)((h&0x83f8u)|((10u+(h>>11)%9u)<<10));
        if(test==2u) {
            static const uint16_t edge[]={0u,0x8000u,1u,0x8001u,0x0100u,0x8100u,
                0x0200u,0x8200u,0x0400u,0x8400u,0x3558u,0xb558u,0x7bf8u,0xfbf8u};
            v=edge[(n*5u+k*7u+(n*k)%13u)%14u];
        }
        if(test==3u) {
            v=(uint16_t)((h&0x03f8u)|0x3800u|((k+n)%2u?0x8000u:0u));
            x[(size_t)(n%M)*K+k]=(uint16_t)((x[(size_t)(n%M)*K+k]&0x807fu)|(125u<<7));
        }
        w[(size_t)n*K+k]=v;
    }
    for(size_t i=0;i<(size_t)N*K;++i)REQUIRE(lie_hc_f16_subset_value(w[i]));
}
static guarded allocate(size_t bytes,cudaStream_t stream) {
    guarded b={0};CUDA(cudaMalloc(&b.base,bytes+2u*GUARD));
    CUDA(cudaMemsetAsync(b.base,0xa5,bytes+2u*GUARD,stream));
    b.view=(lie_cuda_span){(unsigned char *)b.base+GUARD,bytes};return b;
}
static void guards(guarded b,cudaStream_t stream) {
    unsigned char data[2u*GUARD];
    CUDA(cudaMemcpyAsync(data,b.base,GUARD,cudaMemcpyDeviceToHost,stream));
    CUDA(cudaMemcpyAsync(data+GUARD,(unsigned char *)b.view.data+b.view.bytes,
        GUARD,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<sizeof(data);++i)REQUIRE(data[i]==0xa5u);
}
static void submit(submit_fn fn,const lie_cuda_qwen4exp_scalar_mm_args *a) {
    lie_error e={0};lie_status s=fn(a,&e);
    if(s!=LIE_OK){fprintf(stderr,"enqueue status%d: %s\n",s,e.message);exit(1);}
}
static void output(const lie_cuda_qwen4exp_scalar_mm_args *a,float *y,float *p) {
    CUDA(cudaMemcpyAsync(y,a->output.data,(size_t)M*N*4u,cudaMemcpyDeviceToHost,(cudaStream_t)a->stream));
    CUDA(cudaMemcpyAsync(p,a->partials.data,(size_t)M*N*2u*4u,cudaMemcpyDeviceToHost,(cudaStream_t)a->stream));
    CUDA(cudaStreamSynchronize((cudaStream_t)a->stream));
}
static unsigned same(const float *a,const float *b,size_t n) {
    return memcmp(a,b,n*4u)==0;
}
static void numerical(unsigned test,const float *reference,const float *actual,size_t n,const char *label) {
    uint64_t mismatches=0;double maximum=0;
    for(size_t i=0;i<n;++i) {
        REQUIRE(isfinite(reference[i])&&isfinite(actual[i]));
        if(memcmp(reference+i,actual+i,4)) {
            if(mismatches<8u)fprintf(stderr,"case%u %s at%zu parent%a candidate%a\n",test,label,i,(double)reference[i],(double)actual[i]);
            ++mismatches;double e=fabs((double)reference[i]-actual[i]);if(e>maximum)maximum=e;
        }
    }
    printf("{\"event\":\"numerics\",\"case\":%u,\"field\":\"%s\",\"values\":%zu,\"mismatches\":%llu,\"max_abs\":%.17g}\n",test,label,n,(unsigned long long)mismatches,maximum);
    REQUIRE(!mismatches);
}
static void sparse_oracle(const uint16_t *x,const float *y,const float *p) {
    for(unsigned row=0;row<M;++row)for(unsigned n=0;n<N;++n) {
        double part[2]={0.,0.};
        for(unsigned t=0;t<4u;++t)part[t/2u]+=(double)bf(x[(size_t)row*K+position(n,t)])*hf(sparse_weight(n,t));
        const size_t at=(size_t)row*N+n;
        for(unsigned s=0;s<2u;++s)
            REQUIRE(fabs((double)p[(size_t)s*M*N+at]-part[s])<=1e-6+fabs(part[s])*2e-6);
        REQUIRE(fabs((double)y[at]-(part[0]+part[1]))<=1e-6+fabs(part[0]+part[1])*2e-6);
    }
}
static void frame(FILE *f,unsigned test,float *y,float *p,unsigned write) {
    const uint32_t expected[8]={0x48465331u,1u,test,M,N,K,2u,M*N};uint32_t h[8];
    if(write) {
        REQUIRE(fwrite(expected,sizeof(expected),1u,f)==1u);
        REQUIRE(fwrite(y,4u,(size_t)M*N,f)==(size_t)M*N);
        REQUIRE(fwrite(p,4u,(size_t)M*N*2u,f)==(size_t)M*N*2u);
        REQUIRE(!fflush(f));
    } else {
        REQUIRE(fread(h,sizeof(h),1u,f)==1u&&!memcmp(h,expected,sizeof(h)));
        REQUIRE(fread(y,4u,(size_t)M*N,f)==(size_t)M*N);
        REQUIRE(fread(p,4u,(size_t)M*N*2u,f)==(size_t)M*N*2u);
    }
}
static cudaGraphExec_t graph(submit_fn fn,const lie_cuda_qwen4exp_scalar_mm_args *a,unsigned steps) {
    cudaGraph_t g=NULL;cudaGraphExec_t exec=NULL;
    CUDA(cudaStreamBeginCapture((cudaStream_t)a->stream,cudaStreamCaptureModeThreadLocal));
    for(unsigned i=0;i<steps;++i)submit(fn,a);
    CUDA(cudaStreamEndCapture((cudaStream_t)a->stream,&g));
    CUDA(cudaGraphInstantiateWithFlags(&exec,g,0u));CUDA(cudaGraphDestroy(g));return exec;
}
static void timing(unsigned test,unsigned reference,const lie_cuda_qwen4exp_scalar_mm_args *a) {
    submit_fn fn=reference?lie_cuda_qwen4exp_scalar_mm_enqueue:lie_cuda_hc_f16_subset_prefill_enqueue;
    cudaGraphExec_t exec=graph(fn,a,GRAPH_STEPS);cudaStream_t s=(cudaStream_t)a->stream;
    cudaEvent_t start=NULL,end=NULL;CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&end));
    for(unsigned i=0;i<3u;++i){CUDA(cudaGraphLaunch(exec,s));}
    CUDA(cudaStreamSynchronize(s));
    for(unsigned rep=0;rep<REPEATS;++rep) {
        CUDA(cudaEventRecord(start,s));CUDA(cudaGraphLaunch(exec,s));CUDA(cudaEventRecord(end,s));
        CUDA(cudaEventSynchronize(end));float ms=0;CUDA(cudaEventElapsedTime(&ms,start,end));REQUIRE(isfinite(ms)&&ms>0.f);
        printf("{\"event\":\"timing\",\"case\":%u,\"reference\":%s,\"rep\":%u,\"repetitions\":%u,\"GPU_ms\":%.9g}\n",test,reference?"true":"false",rep,GRAPH_STEPS,(double)ms);
    }
    CUDA(cudaEventDestroy(start));CUDA(cudaEventDestroy(end));CUDA(cudaGraphExecDestroy(exec));
}
static unsigned invalid(const lie_cuda_qwen4exp_scalar_mm_args *a) {
    for(unsigned i=0;i<10u;++i) {
        lie_cuda_qwen4exp_scalar_mm_args bad=*a;
        if(i==0u)--bad.output.bytes;
        if(i==1u)--bad.partials.bytes;
        if(i==2u)bad.partials.data=NULL;
        if(i==3u)bad.n=319u;
        if(i==4u)bad.x.data=(unsigned char *)bad.x.data+2u;
        if(i==5u)bad.partials=bad.output;
        if(i==6u)bad.stream=NULL;
        if(i==7u)bad.weight_type=LIE_GGUF_F32;
        if(i==8u)bad.output_f32=0u;
        if(i==9u)bad.m=2047u;
        REQUIRE(lie_cuda_hc_f16_subset_prefill_enqueue(&bad,NULL)!=LIE_OK);
    }
    return 10u;
}
int main(int argc,char **argv) {
    if(argc==2&&!strcmp(argv[1],"--help")) {
        puts("Usage: hc-f16-subset --record-reference OUTPUT | SAVED-REFERENCE OUTPUT [--timing]");return 0;
    }
    REQUIRE(argc==3||argc==4);
    const unsigned reference=!strcmp(argv[1],"--record-reference");
    const unsigned measure=reference||(argc==4&&!strcmp(argv[3],"--timing"));
    int devices=0;CUDA(cudaGetDeviceCount(&devices));if(!devices)return 77;
    cudaStream_t s=NULL;CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    const size_t ycount=(size_t)M*N,pcount=ycount*2u;
    uint16_t *x=malloc((size_t)M*K*2u),*w=malloc((size_t)N*K*2u);
    float *y=malloc(ycount*4u),*p=malloc(pcount*4u),*ry=malloc(ycount*4u),*rp=malloc(pcount*4u);
    REQUIRE(x&&w&&y&&p&&ry&&rp);
    guarded dx=allocate((size_t)M*K*2u,s),dw=allocate((size_t)N*K*2u,s),
        dy=allocate(ycount*4u,s),dp=allocate(pcount*4u,s);
    lie_cuda_qwen4exp_scalar_mm_args a={.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
        .struct_bytes=sizeof(a),.m=M,.n=N,.k=K,.input_stride=K,.weight_type=LIE_GGUF_F16,
        .output_f32=1u,.stream=s,.x=dx.view,.weights=dw.view,.output=dy.view,.partials=dp.view};
    lie_cuda_qwen4exp_scalar_mm_sizes z;REQUIRE(lie_cuda_qwen4exp_scalar_mm_validate(&a,&z,NULL)==LIE_OK&&z.split_k==2u);
    FILE *out=fopen(argv[2],"wbx"),*ref=reference?NULL:fopen(argv[1],"rb");REQUIRE(out&&(reference||ref));
    uint32_t resources[20];REQUIRE(lie_cuda_hc_f16_subset_prefill_info(resources,20u,NULL)==LIE_OK);
    for(unsigned i=0;i<2u;++i) {
        uint32_t *r=resources+i*10u;
        printf("{\"event\":\"resource\",\"entry\":%u,\"registers\":%u,\"static_shared\":%u,\"dynamic_shared\":%u,\"local\":%u,\"capacity_blocks\":%u,\"SMs\":%u,\"shared_per_SM\":%u,\"registers_per_SM\":%u,\"threads_per_SM\":%u,\"threads\":%u}\n",i,r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9]);
    }
    unsigned invalid_count=0u,mutants=0u;
    for(unsigned test=0;test<CASES;++test) {
        operands(test,x,w);
        CUDA(cudaMemcpyAsync(dx.view.data,x,(size_t)M*K*2u,cudaMemcpyHostToDevice,s));
        CUDA(cudaMemcpyAsync(dw.view.data,w,(size_t)N*K*2u,cudaMemcpyHostToDevice,s));
        submit_fn fn=reference?lie_cuda_qwen4exp_scalar_mm_enqueue:lie_cuda_hc_f16_subset_prefill_enqueue;
        submit(fn,&a);output(&a,y,p);
        if(!test)sparse_oracle(x,y,p);
        if(!reference) {
            frame(ref,test,ry,rp,0u);numerical(test,ry,y,ycount,"output");numerical(test,rp,p,pcount,"partials");
            invalid_count+=invalid(&a);
            cudaGraphExec_t replay=graph(fn,&a,1u);
            CUDA(cudaMemsetAsync(dy.view.data,0xa5,ycount*4u,s));CUDA(cudaMemsetAsync(dp.view.data,0xa5,pcount*4u,s));
            CUDA(cudaGraphLaunch(replay,s));output(&a,y,p);CUDA(cudaGraphExecDestroy(replay));
            numerical(test,ry,y,ycount,"graph-output");numerical(test,rp,p,pcount,"graph-partials");
            y[ycount-1u]=nextafterf(y[ycount-1u],INFINITY);REQUIRE(!same(ry,y,ycount));y[ycount-1u]=ry[ycount-1u];++mutants;
            p[pcount-1u]=nextafterf(p[pcount-1u],INFINITY);REQUIRE(!same(rp,p,pcount));p[pcount-1u]=rp[pcount-1u];++mutants;
            unsigned peer=1u;while(peer<M&&!memcmp(y,y+(size_t)peer*N,N*4u))++peer;REQUIRE(peer<M);
            for(unsigned n=0;n<N;++n){float t=y[n];y[n]=y[(size_t)peer*N+n];y[(size_t)peer*N+n]=t;}
            REQUIRE(!same(ry,y,ycount));memcpy(y,ry,ycount*4u);++mutants;
        }
        frame(out,test,y,p,1u);guards(dx,s);guards(dw,s);guards(dy,s);guards(dp,s);
        if(measure)timing(test,reference,&a);
        if(!reference&&test==0u) {
            const unsigned at=position(0u,0u);uint16_t changed=(uint16_t)(x[at]^0x8000u);
            CUDA(cudaMemcpyAsync((uint16_t *)dx.view.data+at,&changed,2u,cudaMemcpyHostToDevice,s));
            submit(fn,&a);output(&a,y,p);REQUIRE(!same(ry,y,ycount));++mutants;
        }
        printf("{\"event\":\"case\",\"case\":%u,\"reference\":%s,\"output_values\":%zu,\"partial_values\":%zu,\"oracle_values\":%u}\n",test,reference?"true":"false",ycount,pcount,test==0u?M*N*3u:0u);
    }
    if(ref){REQUIRE(fgetc(ref)==EOF);REQUIRE(!fclose(ref));}REQUIRE(!fclose(out));
    CUDA(cudaStreamSynchronize(s));guarded all[]={dx,dw,dy,dp};
    for(unsigned i=0;i<4u;++i){CUDA(cudaFree(all[i].base));}
    CUDA(cudaStreamDestroy(s));
    free(x);free(w);free(y);free(p);free(ry);free(rp);
    printf("{\"event\":\"complete\",\"exit_code\":0,\"cases\":4,\"reference\":%s,\"exact_output_bytes\":31457280,\"invalid_loans\":%u,\"mutants\":%u,\"guard_regions\":32,\"sparse_oracle_values\":1966080}\n",reference?"true":"false",invalid_count,mutants);
    return 0;
}
