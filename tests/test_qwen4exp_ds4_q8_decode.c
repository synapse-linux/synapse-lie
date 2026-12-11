/* SPDX-License-Identifier: MIT */
/* Independent double-dot oracle for raw/packed DS4 Q8 source arithmetic. */
#include "lie/cuda_q8_0_mm.h"
#include <cuda_runtime_api.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern lie_status lie_test_q8_0_mm_spark_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
extern lie_status lie_test_q8_0_mm_ds4_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
extern lie_status lie_test_q8_0_mm_ds4_packed_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
static int selected_only,packed_source,gdn_cohort;
static int good(cudaError_t c,const char *where) {
    if(c==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(c));return 0;
}
static uint16_t bf(float x) {
    uint32_t u;memcpy(&u,&x,4u);u+=0x7fffu+((u>>16u)&1u);return (uint16_t)(u>>16u);
}
static float fb(uint16_t h) {
    uint32_t u=(uint32_t)h<<16u;float x;memcpy(&x,&u,4u);return x;
}
static double half(uint16_t u) {
    const unsigned exp=(u>>10u)&31u;
    double x=exp?ldexp(1.0+(u&1023u)/1024.0,(int)exp-15):ldexp(u&1023u,-24);
    return u&0x8000u?-x:x;
}
static int launch(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,int spark) {
    lie_error e={0};lie_status s=spark?lie_test_q8_0_mm_spark_enqueue(a,guard,&e):
        packed_source?lie_test_q8_0_mm_ds4_packed_enqueue(a,guard,&e):
        selected_only?(guard.data?lie_cuda_q8_0_mm_guarded_enqueue(a,guard,&e):
            lie_cuda_q8_0_mm_enqueue(a,&e)):lie_test_q8_0_mm_ds4_enqueue(a,guard,&e);
    if(s==LIE_OK)return 1;
    fprintf(stderr,"Q8 enqueue: %s\n",e.message);return 0;
}
static int elapsed(const lie_cuda_q8_0_mm_args *a,int spark,float *ms) {
    cudaEvent_t begin=NULL,end=NULL;int ok=0;
    if(!good(cudaEventCreate(&begin),"event")||!good(cudaEventCreate(&end),"event"))goto done;
    for(unsigned i=0;i<4u;++i)if(!launch(a,(lie_cuda_span){0},spark))goto done;
    if(!good(cudaEventRecord(begin,a->stream),"record"))goto done;
    for(unsigned i=0;i<64u;++i)if(!launch(a,(lie_cuda_span){0},spark))goto done;
    if(!good(cudaEventRecord(end,a->stream),"record")||
       !good(cudaEventSynchronize(end),"complete")||
       !good(cudaEventElapsedTime(ms,begin,end),"elapsed"))goto done;
    ok=1;
done:
    if(begin)cudaEventDestroy(begin);
    if(end)cudaEventDestroy(end);
    return ok;
}
static int one(unsigned m,unsigned n,unsigned k,unsigned stride,unsigned offset,
               unsigned f32,unsigned expected,cudaStream_t stream,int timed) {
    const size_t xb=(size_t)m*stride*2u,wb=(size_t)n*(k/32u)*34u;
    const size_t ob=(size_t)m*n*(f32?4u:2u);
    uint16_t *hx=malloc(xb);uint8_t *hw=malloc(wb);void *ho=malloc(ob);
    void *dx=NULL,*dw=NULL,*out=NULL,*scratch=NULL,*codes=NULL,*scales=NULL,*guard=NULL;
    cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;
    lie_error e={0};lie_cuda_q8_0_pack_sizes pack={0};
    uint64_t pb=0;uint32_t splits=0;int ok=0;
    double max_error=0;unsigned checked=0;
    if(!hx||!hw||!ho)goto done;
    for(size_t i=0;i<(size_t)m*stride;++i) {
        const int v=(int)((i*97u+(i/31u)*13u)%511u)-255;
        hx[i]=bf(v/263.f);
    }
    for(unsigned r=0;r<n;++r)for(unsigned g=0;g<k/32u;++g) {
        uint8_t *b=hw+((size_t)r*(k/32u)+g)*34u;
        uint16_t scale=(uint16_t)(0x1955u+(r*37u+g*71u)%1535u);
        if((r+g)%5u==0u)scale|=0x8000u;
        memcpy(b,&scale,2u);
        for(unsigned i=0;i<32u;++i)b[i+2u]=(uint8_t)((r*11u+g*53u+i*17u)%256u);
    }
    if(lie_cuda_q8_0_mm_partial_bytes(m,n,k,&pb,&splits,&e)!=LIE_OK)goto done;
    if(!pb)pb=4u;
    if(!good(cudaMalloc(&dx,xb+offset),"x")||!good(cudaMalloc(&dw,wb+2u),"weights")||
       !good(cudaMalloc(&out,ob),"output")||!good(cudaMalloc(&scratch,pb),"partials")||
       !good(cudaMalloc(&guard,4u),"guard")||
       !good(cudaMemcpy((char *)dx+offset,hx,xb,cudaMemcpyHostToDevice),"x upload")||
       !good(cudaMemcpy((char *)dw+2u,hw,wb,cudaMemcpyHostToDevice),"weight upload"))goto done;
    lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=m,.n=n,.k=k,.input_stride=stride,.output_f32=f32,.mode=LIE_CUDA_QMM_DECODE,
        .stream=stream,.x={(char *)dx+offset,xb},.weights={(char *)dw+2u,wb},
        .output={out,ob},.partials={scratch,pb}};
    if(lie_cuda_q8_0_mm_ds4_decode_warps(&a)!=expected ||
       (gdn_cohort&&lie_cuda_q8_0_mm_ds4_decode_selected(&a)!=expected)) {
        fputs("Wrong DS4 selection\n",stderr);goto done;
    }
    if(n>=64u) {
        if(lie_cuda_q8_0_pack_plan(n,k,&pack,&e)!=LIE_OK||
           !good(cudaMalloc(&codes,pack.code_bytes),"codes")||
           !good(cudaMalloc(&scales,pack.scale_bytes),"scales")||
           lie_cuda_q8_0_pack_enqueue(a.weights,n,k,(lie_cuda_span){codes,pack.code_bytes},
               (lie_cuda_span){scales,pack.scale_bytes},stream,&e)!=LIE_OK)goto done;
        a.packed_codes=(lie_cuda_span){codes,pack.code_bytes};
        a.packed_scales=(lie_cuda_span){scales,pack.scale_bytes};
    }
    if(!good(cudaMemsetAsync(scratch,0xa5,pb,stream),"poison scratch")||
       !launch(&a,(lie_cuda_span){0},0)||!good(cudaStreamSynchronize(stream),"complete Q8")||
       !good(cudaMemcpy(ho,out,ob,cudaMemcpyDeviceToHost),"output download"))goto done;
    for(size_t i=0;i<(size_t)m*n;++i) {
        const float v=f32?((float *)ho)[i]:fb(((uint16_t *)ho)[i]);
        if(!isfinite(v)) {fputs("Non-finite Q8 output\n",stderr);goto done;}
    }
    if(gdn_cohort) {
        lie_cuda_q8_0_mm_args single=a;
        single.m=1u;
        single.x.bytes=(uint64_t)stride*2u;
        single.output.bytes=(uint64_t)n*2u;
        for(unsigned row=0;row<m;++row) {
            single.x.data=(uint16_t *)a.x.data+(size_t)row*stride;
            single.output.data=(uint16_t *)a.output.data+(size_t)row*n;
            if(!launch(&single,(lie_cuda_span){0},0))goto done;
        }
        void *serial=malloc(ob);
        if(!serial)goto done;
        const int exact=good(cudaStreamSynchronize(stream),"singleton cohort reference")&&
            good(cudaMemcpy(serial,out,ob,cudaMemcpyDeviceToHost),"singleton rows download")&&
            memcmp(serial,ho,ob)==0;
        free(serial);
        if(!exact) {fputs("Grouped GDN output differs from singleton reductions\n",stderr);goto done;}
    }
    /* All small matrices; evenly spaced columns and both tails for full model
     * shapes. Oracle uses original bytes and FP64, never a CUDA reduction copy. */
    const unsigned samples=n<=1024u?n:65u;
    for(unsigned t=0;t<m;++t)for(unsigned j=0;j<samples;++j) {
        const unsigned r=n<=1024u?j:(unsigned)((uint64_t)j*(n-1u)/(samples-1u));
        double want=0,ab=0;
        for(unsigned i=0;i<k;++i) {
            const uint8_t *b=hw+((size_t)r*(k/32u)+i/32u)*34u;
            uint16_t sb;memcpy(&sb,b,2u);
            const double term=fb(hx[(size_t)t*stride+i])*(int8_t)b[2u+i%32u]*half(sb);
            want+=term;ab+=fabs(term);
        }
        const size_t at=(size_t)t*n+r;
        const double actual=f32?((float *)ho)[at]:fb(((uint16_t *)ho)[at]);
        /* gamma bound on longest per-lane F32 chain, eight products, XOR tree
         * and split epilogue. Include the conservative Spark fallback chain. */
        const double u=0x1p-24,ops=expected?(k+255u)/256u+32u:k/32u+32u;
        const double bound=(ops*u/(1.0-ops*u))*ab+1e-9;
        const double lo=f32?want-bound:fb(bf((float)(want-bound)));
        const double hi=f32?want+bound:fb(bf((float)(want+bound)));
        if(actual<lo||actual>hi) {
            fprintf(stderr,"Oracle M%u N%u K%u f32%u row%u col%u: %.9g vs %.12g bound %.6g\n",
                m,n,k,f32,t,r,actual,want,bound);goto done;
        }
        if(fabs(actual-want)>max_error)max_error=fabs(actual-want);
        ++checked;
    }
    if(packed_source) {
        // Storage adaptation must preserve the source arithmetic bit for bit.
        if(lie_test_q8_0_mm_ds4_enqueue(&a,(lie_cuda_span){0},&e)!=LIE_OK||
           !good(cudaStreamSynchronize(stream),"raw source complete"))goto done;
        void *raw=malloc(ob);if(!raw)goto done;
        const int identical=good(cudaMemcpy(raw,out,ob,cudaMemcpyDeviceToHost),
            "raw source download")&&memcmp(raw,ho,ob)==0;
        free(raw);
        if(!identical) {fputs("Packed DS4 differs from raw source arithmetic\n",stderr);goto done;}
    }
    if(expected) {
        uint8_t *p=malloc(pb);if(!p)goto done;
        int untouched=good(cudaMemcpy(p,scratch,pb,cudaMemcpyDeviceToHost),"scratch download");
        for(size_t i=0;i<pb&&untouched;++i)untouched=p[i]==0xa5;
        free(p);if(!untouched) {fputs("DS4 modified unused scratch\n",stderr);goto done;}
    }
    /* Real graph capture/replay with changing immutable guards and bytewise
     * output preservation; no kernel-side allocation or host synchronization. */
    if(!good(cudaMemsetAsync(guard,0,4u,stream),"clear guard")||
       !good(cudaStreamSynchronize(stream),"before capture")||
       !good(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture"))goto done;
    const int launched=launch(&a,(lie_cuda_span){guard,4u},0);
    if(!good(cudaStreamEndCapture(stream,&graph),"end capture")||!launched||
       !good(cudaGraphInstantiate(&exec,graph,0u),"instantiate")||
       !good(cudaGraphLaunch(exec,stream),"graph run")||
       !good(cudaStreamSynchronize(stream),"graph complete"))goto done;
    void *captured=malloc(ob);if(!captured)goto done;
    int same=good(cudaMemcpy(captured,out,ob,cudaMemcpyDeviceToHost),"graph download")&&memcmp(captured,ho,ob)==0;
    free(captured);if(!same) {fputs("Graph differs from direct Q8\n",stderr);goto done;}
    if(!good(cudaMemsetAsync(guard,1,4u,stream),"set guard")||
       !good(cudaMemsetAsync(out,0xa5,ob,stream),"poison output")||
       !good(cudaGraphLaunch(exec,stream),"guarded graph")||
       !good(cudaStreamSynchronize(stream),"guarded completion")||
       !good(cudaMemcpy(ho,out,ob,cudaMemcpyDeviceToHost),"guarded output"))goto done;
    for(size_t i=0;i<ob;++i)if(((uint8_t *)ho)[i]!=0xa5) {
        fputs("Guard failed to preserve output\n",stderr);goto done;
    }
    float ds4[2]={0},spark[2]={0};
    if(timed)for(unsigned repeat=0;repeat<2u;++repeat) {
        if(!elapsed(&a,1,&spark[repeat])||!elapsed(&a,0,&ds4[repeat]))goto done;
    }
    printf("{\"m\":%u,\"n\":%u,\"k\":%u,\"stride\":%u,\"x_offset\":%u,\"f32\":%u,\"ds4_warps\":%u,"
        "\"packed_source\":%s,\"oracle_outputs\":%u,\"max_abs_error\":%.9g,\"graph_guard\":true,\"timed_calls\":%u,"
        "\"spark_ms\":[%.6f,%.6f],\"ds4_ms\":[%.6f,%.6f]}\n",
        m,n,k,stride,offset,f32,expected,packed_source?"true":"false",checked,max_error,timed?64u:0u,
        spark[0],spark[1],ds4[0],ds4[1]);
    ok=1;
done:
    if(exec)cudaGraphExecDestroy(exec);
    if(graph)cudaGraphDestroy(graph);
    if(dx)cudaFree(dx);
    if(dw)cudaFree(dw);
    if(out)cudaFree(out);
    if(scratch)cudaFree(scratch);
    if(codes)cudaFree(codes);
    if(scales)cudaFree(scales);
    if(guard)cudaFree(guard);
    free(hx);free(hw);free(ho);
    return ok;
}
int main(int argc,char **argv) {
    gdn_cohort=argc==2&&strcmp(argv[1],"--gdn-cohort-selected")==0;
    selected_only=gdn_cohort||(argc==2&&strcmp(argv[1],"--selected-only")==0);
    packed_source=argc==2&&strcmp(argv[1],"--packed-source")==0;
    if(argc!=1&&!selected_only&&!packed_source)return 2;
    int devices=0;if(!good(cudaGetDeviceCount(&devices),"devices"))return 1;
    if(!devices)return 77;
    cudaStream_t stream=NULL;
    if(!good(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream"))return 1;
    int ok=1;
    const unsigned shapes[][7]={
        {1,7,32,33,0,4,0},{2,67,96,100,0,4,0},{3,67,256,256,0,4,0},
        {8,67,96,96,0,4,0},{8,7,4128,4128,0,8,0},
        {9,67,96,96,0,0,0},{2,67,96,97,0,0,0},{1,67,96,96,2,0,0},
        {1,320,10240,10240,0,8,1},{1,2560,6144,6144,0,4,1},
        {1,10240,2560,2560,0,4,1},{1,16384,2560,2560,0,4,1},
        {1,13952,2560,2560,0,4,1},{1,248320,2560,2560,0,4,1},
        {1,4,10240,10240,0,8,0},{2,4,10240,10240,0,8,0},
        {4,4,10240,10240,0,8,0},{8,4,10240,10240,0,8,0}};
    if(gdn_cohort) {
        for(unsigned width=2u;width<=8u&&ok;++width)
            ok=one(width,2560u,6144u,6144u,0u,0u,4u,stream,0);
    } else {
        for(unsigned i=0;i<sizeof(shapes)/sizeof(shapes[0])&&ok;++i)
            for(unsigned f=0;f<2u&&ok;++f) {
                const unsigned *s=shapes[i];
                if(selected_only&&i!=8u&&i!=9u&&s[1]!=4u)continue;
                if(packed_source&&(s[1]<64u||!s[5]))continue;
                ok=one(s[0],s[1],s[2],s[3],s[4],f,s[5],stream,s[6]&&f&&!selected_only&&!packed_source);
            }
    }
    ok=good(cudaStreamDestroy(stream),"destroy stream")&&ok;
    return ok?0:1;
}
