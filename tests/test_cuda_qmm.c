/* SPDX-License-Identifier: MIT */
/* Synthetic operator qualification only. No model weights or CPU model forward. */
#include "lie/cuda_qmm.h"
#include "lie/weights.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at line %d: %s\n",__LINE__,#x); exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x); if (r!=cudaSuccess) { fprintf(stderr,"CUDA failed at line %d: %s\n",__LINE__,cudaGetErrorString(r)); exit(3); } } while (0)
static uint16_t bf16(float x) {
    uint32_t u; memcpy(&u,&x,4); u+=0x7fff+((u>>16)&1); return (uint16_t)(u>>16);
}
static float f32(uint16_t x) { uint32_t u=(uint32_t)x<<16; float f;memcpy(&f,&u,4);return f; }
static void b16(unsigned char *p,float v) { uint16_t u=bf16(v);p[0]=(unsigned char)u;p[1]=(unsigned char)(u>>8); }
static float read_b16(const unsigned char *p) { return f32((uint16_t)(p[0]|(p[1]<<8))); }
static float reference(const unsigned char *w,const lie_affine4_layout *l,const uint16_t *x,
                       unsigned col,unsigned split,unsigned prefill) {
    unsigned k=l->columns,groups=k/32;float result=0;
    for (unsigned slice=0;slice<split;++slice) {
        float partial=0;
        for (unsigned g=slice*(groups/split);g<(slice+1)*(groups/split);++g) {
            float s=read_b16(w+l->scales_offset+((size_t)col*groups+g)*2);
            float b=read_b16(w+l->biases_offset+((size_t)col*groups+g)*2);
            float dot=0,sum=0;
            for (unsigned i=0;i<32;++i) {
                unsigned at=g*32+i;
                unsigned q=(w[(size_t)col*(k/2)+at/2]>>(4*(at%2)))&15;
                float v=f32(x[at]);
                if (prefill) partial=fmaf(v,f32(bf16(fmaf((float)q,s,b))),partial);
                else { dot=fmaf(v,(float)q,dot); sum+=v; }
            }
            if (!prefill) partial=fmaf(sum,b,fmaf(dot,s,partial));
        }
        result+=partial;
    }
    return result;
}
static lie_cuda_span device(size_t bytes) {
    void *p=NULL;CUDA(cudaMalloc(&p,bytes));return (lie_cuda_span){p,bytes};
}
static void run(unsigned m,unsigned n,unsigned k,cudaStream_t stream,unsigned *cases) {
    lie_error error={0};lie_affine4_layout raw,frag;
    CHECK(lie_affine4_plan(n,k,0,&raw,&error)==LIE_OK);
    CHECK(lie_affine4_plan(n,k,1,&frag,&error)==LIE_OK);
    unsigned char *w=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(w&&packed);
    for (size_t i=0;i<raw.words_bytes;++i) w[i]=(unsigned char)((i*73+19)^(i>>3));
    for (unsigned c=0;c<n;++c) for (unsigned g=0;g<k/32;++g) {
        size_t at=((size_t)c*(k/32)+g)*2;
        b16(w+raw.scales_offset+at,(float)(1+(c+g)%7)/32);
        b16(w+raw.biases_offset+at,(float)((int)((c+3*g)%9)-4)/2048);
    }
    CHECK(lie_affine4_pack(n,k,w,raw.bytes,packed,frag.bytes,&error)==LIE_OK);
    unsigned stride=k+8;size_t input_bytes=(size_t)m*stride*2,count=(size_t)m*n;
    uint16_t *x=calloc(1,input_bytes),*bits=malloc(count*2);float *out=malloc(count*4),*single=malloc(n*4);
    CHECK(x&&bits&&out&&single);
    for (unsigned r=0;r<m;++r) for (unsigned c=0;c<k;++c) x[(size_t)r*stride+c]=bf16((float)((int)((r*19+c*17)%31)-15)/16);
    lie_cuda_span weights=device(frag.bytes),dx=device(input_bytes),dy=device(count*4+64),sums=device((size_t)m*(k/32)*4);
    CHECK(frag.bytes+input_bytes+dy.bytes+sums.bytes<64u*1024u*1024u);
    CUDA(cudaMemcpy(weights.data,packed,frag.bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dx.data,x,input_bytes,cudaMemcpyHostToDevice));
    lie_cuda_qmm_args a={.abi_version=LIE_CUDA_QMM_ABI,.struct_bytes=sizeof(a),.m=m,.n=n,.k=k,
        .input_stride=stride,.stream=stream,.x=dx,.words={weights.data,frag.words_bytes},
        .scales={(unsigned char *)weights.data+frag.scales_offset,frag.biases_offset-frag.scales_offset},
        .biases={(unsigned char *)weights.data+frag.biases_offset,frag.bytes-frag.biases_offset},.sums=sums,.output=dy};
    lie_cuda_span gate=device(4),uninit_weights=device(frag.bytes),uninit_x=device(input_bytes),uninit_sums=device(sums.bytes);
    CUDA(cudaMemset(gate.data,0,4));
    for (unsigned mode=0;mode<2;++mode) for (unsigned tile=0;tile<(mode?LIE_CUDA_QMM_PREFILL_TILE_COUNT:1);++tile) {
        a.mode=mode;a.tile=tile;a.output_f32=1;
        lie_cuda_qmm_sizes sizes;CHECK(lie_cuda_qmm_plan(&a,&sizes,&error)==LIE_OK);
        CUDA(cudaMemset(dy.data,0xa5,dy.bytes));
        lie_status status=lie_cuda_qmm_enqueue(&a,&error);
        if (status!=LIE_OK) fprintf(stderr,"m=%u n=%u k=%u mode=%u tile=%u: %s\n",m,n,k,mode,tile,error.message);
        CHECK(status==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(out,dy.data,count*4,cudaMemcpyDeviceToHost));
        unsigned char guard[64];CUDA(cudaMemcpy(guard,(unsigned char *)dy.data+count*4,64,cudaMemcpyDeviceToHost));
        for (unsigned i=0;i<64;++i) CHECK(guard[i]==0xa5);
        float max_error=0;
        for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
            float want=reference(w,&raw,x+(size_t)r*stride,c,sizes.split_k,mode),got=out[(size_t)r*n+c];
            float delta=fabsf(got-want);if (delta>max_error) max_error=delta;
            if (!isfinite(got) || delta>0.00005f+fabsf(want)*0.00003f) {
                fprintf(stderr,"Mismatch row=%u column=%u got=%.9g expected=%.9g\n",r,c,got,want);exit(4);
            }
        }
        CUDA(cudaMemset(dy.data,0xa5,dy.bytes));
        CHECK(lie_cuda_qmm_guarded_enqueue_summed(&a,gate,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        float *guarded=malloc(count*4);CHECK(guarded);CUDA(cudaMemcpy(guarded,dy.data,count*4,cudaMemcpyDeviceToHost));CHECK(!memcmp(guarded,out,count*4));free(guarded);
        CUDA(cudaMemset(dy.data,0xa5,dy.bytes));CHECK(lie_cuda_qmm_guarded_enqueue(&a,gate,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        guarded=malloc(count*4);CHECK(guarded);CUDA(cudaMemcpy(guarded,dy.data,count*4,cudaMemcpyDeviceToHost));CHECK(!memcmp(guarded,out,count*4));free(guarded);
        a.output_f32=0;CHECK(lie_cuda_qmm_enqueue(&a,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(bits,dy.data,count*2,cudaMemcpyDeviceToHost));
        for (size_t i=0;i<count;++i) CHECK(bits[i]==bf16(out[i]));
        CUDA(cudaMemset(dy.data,0xa5,dy.bytes));CHECK(lie_cuda_qmm_guarded_enqueue_summed(&a,gate,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        uint16_t *gbits=malloc(count*2);CHECK(gbits);CUDA(cudaMemcpy(gbits,dy.data,count*2,cudaMemcpyDeviceToHost));CHECK(!memcmp(gbits,bits,count*2));free(gbits);
        /* Nonzero immutable guard suppresses even uninitialized operand reads. */
        unsigned stop=1;CUDA(cudaMemcpy(gate.data,&stop,4,cudaMemcpyHostToDevice));lie_cuda_qmm_args blocked=a;
        blocked.x=uninit_x;blocked.sums=uninit_sums;blocked.words.data=uninit_weights.data;
        blocked.scales.data=(char*)uninit_weights.data+frag.scales_offset;blocked.biases.data=(char*)uninit_weights.data+frag.biases_offset;
        for(unsigned format=0;format<2;++format) {
            blocked.output_f32=format;CUDA(cudaMemset(dy.data,0xa5,dy.bytes));CHECK(lie_cuda_qmm_guarded_enqueue_summed(&blocked,gate,&error)==LIE_OK);CHECK(lie_cuda_qmm_guarded_enqueue(&blocked,gate,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
            unsigned char *untouched=malloc(dy.bytes);CHECK(untouched);CUDA(cudaMemcpy(untouched,dy.data,dy.bytes,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<dy.bytes;++i) CHECK(untouched[i]==0xa5);
            free(untouched);
        }
        CUDA(cudaMemset(gate.data,0,4));
        a.output_f32=1;
        // Batch/row-tile changes must preserve each row's exact FP32 bits.
        unsigned row=m/2;a.m=1;
        a.x=(lie_cuda_span){(unsigned char *)dx.data+(size_t)row*stride*2,(uint64_t)k*2};
        CHECK(lie_cuda_qmm_enqueue(&a,&error)==LIE_OK);CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(single,dy.data,n*4,cudaMemcpyDeviceToHost));CHECK(!memcmp(single,out+(size_t)row*n,n*4));
        a.m=m;a.x=dx;
        ++*cases;
        printf("{\"m\":%u,\"n\":%u,\"k\":%u,\"mode\":%u,\"tile\":%u,\"split_k\":%u,\"max_error\":%.9g,\"row_exact\":true,\"guard_exact\":true,\"guard_suppresses_reads\":true}\n",m,n,k,mode,tile,sizes.split_k,max_error);
    }
    lie_cuda_qmm_args bad=a;bad.words.bytes=0;
    CHECK(lie_cuda_qmm_enqueue(&bad,&error)==LIE_INVALID);
    CUDA(cudaFree(gate.data));CUDA(cudaFree(uninit_weights.data));CUDA(cudaFree(uninit_x.data));CUDA(cudaFree(uninit_sums.data));
    CUDA(cudaFree(sums.data));CUDA(cudaFree(dy.data));CUDA(cudaFree(dx.data));CUDA(cudaFree(weights.data));
    free(single);free(out);free(bits);free(x);free(packed);free(w);
}
int main(void) {
    CUDA(cudaSetDevice(0));int major=0,minor=0;
    CUDA(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0));
    CUDA(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,0));
    CHECK(major==12 && minor==1);
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    unsigned cases=0;
    const unsigned shapes[][3]={{1,1,32},{7,65,512},{17,129,2048},{33,63,64},{129,128,256}};
    for (unsigned i=0;i<sizeof(shapes)/sizeof(*shapes);++i) run(shapes[i][0],shapes[i][1],shapes[i][2],stream,&cases);
    CUDA(cudaStreamDestroy(stream));
    printf("CUDA affine32 synthetic operators: %u cases PASS (NOT MODEL INFERENCE; NOT PERFORMANCE)\n",cases);
    return 0;
}
