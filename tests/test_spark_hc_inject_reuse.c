/* SPDX-License-Identifier: MIT */
/* Full-output synthetic CUDA fixture. No model forward or PP/TG claim. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 10240u
#define CHECK(x) do { cudaError_t s_=(x); if(s_!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(s_)); exit(1); } } while(0)
typedef lie_status (*enqueue_fn)(const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
static const enqueue_fn candidate=lie_cuda_qwen4exp_scalar_mm_n4_input_reuse_enqueue;
static float bf(uint16_t v) { uint32_t b=(uint32_t)v<<16; float x;memcpy(&x,&b,4);return x; }
static float hf(uint16_t v) {
    unsigned e=(v>>10)&31u, m=v&1023u;
    float x=e?ldexpf(1.f+m/1024.f,(int)e-15):ldexpf((float)m,-24);
    return v&0x8000u?-x:x;
}
static uint32_t mix(uint32_t x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
static uint16_t input(uint32_t row,uint32_t col,unsigned pattern) {
    uint32_t h=mix(row*673u+col*71u+123u);
    if(pattern==1)return (uint16_t)((h&0x807fu)|((119u+(h>>9)%12u)<<7));
    if(pattern==2)return col==(row*37u)%K?(uint16_t)(0x3f80u+(row&63u)):0;
    if(pattern==3)return (uint16_t)((h&0x807fu)|((1u+(h>>9)%7u)<<7));
    return (uint16_t)((h&0x807fu)|((123u+(h>>9)%5u)<<7));
}
static uint16_t weight(unsigned row,unsigned col,unsigned pattern) {
    uint32_t h=mix(row*897u+col*167u+27u);
    if(pattern==3)return (uint16_t)((h&0x83ffu)|((25u+(h>>11)%6u)<<10));
    return (uint16_t)((h&0x83ffu)|((10u+(h>>11)%9u)<<10));
}
/* Independent CPU simulation of the documented source-FMA dot-product tree;
 * each stripe and all output elements are checked. A separate FP64 error
 * magnitude is reported, not used to invent a changed rounding contract. */
static float oracle(const uint16_t *x,const float *w) {
    float lane[32]={0};
    for(unsigned l=0;l<32;++l)
        for(unsigned c=l;c<K;c+=32)lane[l]=fmaf(bf(x[c]),w[c],lane[l]);
    for(unsigned d=16;d;d>>=1)
        for(unsigned l=0;l<d;++l)lane[l]=lane[l]+lane[l+d];
    return lane[0];
}
static int exact(const float *x,const float *y,size_t n) {
    for(size_t i=0;i<n;++i)
        if(!isfinite(x[i])||!isfinite(y[i])||memcmp(x+i,y+i,4))return 0;
    return 1;
}
static void launch(enqueue_fn fn,const lie_cuda_qwen4exp_scalar_mm_args *a) {
    lie_error e={0};lie_status s=fn(a,&e);
    if(s!=LIE_OK){fprintf(stderr,"enqueue %d: %s\n",s,e.message);exit(1);}
}
static float timing(enqueue_fn fn,const lie_cuda_qwen4exp_scalar_mm_args *a,
    cudaEvent_t start,cudaEvent_t end) {
    CHECK(cudaEventRecord(start,(cudaStream_t)a->stream));
    for(unsigned i=0;i<32;++i)launch(fn,a);
    CHECK(cudaEventRecord(end,(cudaStream_t)a->stream));
    CHECK(cudaEventSynchronize(end));float ms=0;CHECK(cudaEventElapsedTime(&ms,start,end));
    assert(isfinite(ms)&&ms>0);return ms/32;
}
static void run_case(unsigned rows,unsigned pattern,unsigned unaligned,
    unsigned measure,FILE *frames) {
    unsigned stride=K+(unaligned?3u:0u);size_t nx=(size_t)rows*stride,nw=4u*K,ny=rows*4u;
    uint16_t *x=malloc(nx*2),*w=malloc(nw*2);float *wf=malloc(nw*4),*ref=malloc(ny*4);
    float *control=malloc(ny*4),*got=malloc(ny*4),*split=malloc(ny*4);
    assert(x&&w&&wf&&ref&&control&&got&&split);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<stride;++c)x[(size_t)r*stride+c]=input(r,c,pattern);
    for(unsigned n=0;n<4;++n)for(unsigned c=0;c<K;++c) {
        size_t i=n*K+c;w[i]=weight(n,c,pattern);wf[i]=hf(w[i]);
    }
    for(unsigned r=0;r<rows;++r)for(unsigned n=0;n<4;++n)ref[r*4u+n]=oracle(x+(size_t)r*stride,wf+n*K);
    void *rx=NULL,*rw=NULL,*ry=NULL;CHECK(cudaMalloc(&rx,nx*2+8));CHECK(cudaMalloc(&rw,nw*2+8));
    CHECK(cudaMalloc(&ry,ny*4+32));cudaStream_t stream;CHECK(cudaStreamCreate(&stream));
    void *dx=(char *)rx+unaligned*2u,*dw=(char *)rw+unaligned*2u,*dy=(char *)ry+16;
    CHECK(cudaMemcpy(dx,x,nx*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,w,nw*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemset(ry,0xa5,ny*4+32));
    lie_cuda_qwen4exp_scalar_mm_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,.struct_bytes=sizeof(a),
        .m=rows,.n=4,.k=K,.input_stride=stride,.weight_type=LIE_GGUF_F16,.output_f32=1,
        .stream=stream,.x={dx,nx*2},.weights={dw,nw*2},.output={dy,ny*4}};
    launch(lie_cuda_qwen4exp_scalar_mm_enqueue,&a);CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(control,dy,ny*4,cudaMemcpyDeviceToHost));
    launch(candidate,&a);CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(got,dy,ny*4,cudaMemcpyDeviceToHost));
    unsigned char guards[32];CHECK(cudaMemcpy(guards,ry,16,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(guards+16,(char *)ry+16+ny*4,16,cudaMemcpyDeviceToHost));
    for(unsigned i=0;i<32;++i)assert(guards[i]==0xa5);
    if(!exact(ref,control,ny)||!exact(ref,got,ny)) {
        for(size_t i=0;i<ny;++i)if(memcmp(ref+i,got+i,4)||memcmp(ref+i,control+i,4))
            fprintf(stderr,"m=%u pattern=%u index=%zu CPU=%a control=%a candidate=%a\n",rows,pattern,i,ref[i],control[i],got[i]);
        exit(1);
    }
    got[ny/2]=nextafterf(got[ny/2],INFINITY);assert(!exact(ref,got,ny));got[ny/2]=ref[ny/2];
    lie_cuda_qwen4exp_scalar_mm_args bad=a;bad.n=5;assert(candidate(&bad,NULL)==LIE_INVALID);
    bad=a;bad.k=K-1;assert(candidate(&bad,NULL)==LIE_INVALID);
    bad=a;bad.output_f32=0;assert(candidate(&bad,NULL)==LIE_INVALID);
    bad=a;bad.output.bytes-=4;assert(candidate(&bad,NULL)!=LIE_OK);
    bad=a;bad.m=0;assert(candidate(&bad,NULL)!=LIE_OK);
    double split_error=0;
    if(rows==1&&!unaligned) {
        launch(lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue,&a);CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(split,dy,ny*4,cudaMemcpyDeviceToHost));
        for(unsigned n=0;n<4;++n) {
            double truth=0,scale=0;
            for(unsigned c=0;c<K;++c){double v=(double)bf(x[c])*wf[n*K+c];truth+=v;scale+=fabs(v);}
            assert(isfinite(split[n])&&fabs((double)split[n]-truth)<=1e-5*scale+1e-30);
            double e=fabs((double)split[n]-truth);if(e>split_error)split_error=e;
        }
    }
    uint32_t header[4]={rows,pattern,unaligned,(uint32_t)ny};
    if(frames) {
        assert(fwrite(header,sizeof(header),1,frames)==1);
        assert(fwrite(ref,4,ny,frames)==ny&&fwrite(control,4,ny,frames)==ny&&fwrite(got,4,ny,frames)==ny);
    }
    printf("{\"case\":\"exact\",\"m\":%u,\"pattern\":%u,\"unaligned\":%u,\"values\":%zu,\"corruption_rejected\":true,\"guards\":true,\"split8_max_abs_error\":%.9g}\n",
        rows,pattern,unaligned,ny,split_error);
    if(measure) {
        cudaEvent_t start,end;CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
        enqueue_fn parent=rows==1?lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue:lie_cuda_qwen4exp_scalar_mm_enqueue;
        for(unsigned i=0;i<8;++i){launch(parent,&a);launch(candidate,&a);}
        CHECK(cudaStreamSynchronize(stream));
        for(unsigned rep=0;rep<4;++rep)for(unsigned arm=0;arm<4;++arm) {
            int b=arm==1||arm==2;float ms=timing(b?candidate:parent,&a,start,end);
            printf("{\"case\":\"timing\",\"m\":%u,\"rep\":%u,\"arm\":%u,\"candidate\":%s,\"launches\":32,\"ms_per_launch\":%.9g,\"control\":\"%s\"}\n",
                rows,rep,arm,b?"true":"false",ms,rows==1?"selected_split8":"selected_scalar");
        }
        CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));
    }
    CHECK(cudaStreamDestroy(stream));CHECK(cudaFree(rx));CHECK(cudaFree(rw));CHECK(cudaFree(ry));
    free(x);free(w);free(wf);free(ref);free(control);free(got);free(split);
}
int main(int argc,char **argv) {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    FILE *frames=argc==2?fopen(argv[1],"wb"):NULL;if(argc==2)assert(frames);
    const unsigned rows[]={1,2,4,8,16,32,65,2048};
    for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)run_case(rows[i],0,0,1,frames);
    for(unsigned p=1;p<=3;++p)for(unsigned i=0;i<3;++i)run_case(i==0?1:i==1?17:65,p,0,0,frames);
    run_case(17,1,1,0,frames);
    if(frames)assert(fclose(frames)==0);
    puts("{\"summary\":\"pass\",\"exact_cases\":18,\"timed_shapes\":8,\"full_output_oracle\":true}");
    return 0;
}
