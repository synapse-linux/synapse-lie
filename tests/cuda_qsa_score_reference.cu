// SPDX-License-Identifier: MIT
// Independent scalar FP64 GPU formula, synthetic operator data only.
#include "lie/cuda_qsa_score.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
namespace {
__device__ float bf(double x) { return __bfloat162float(__float2bfloat16_rn((float)x)); }
__global__ void fill(lie_cuda_qsa_score_args a,unsigned seed) {
    size_t at=(size_t)blockIdx.x*256+threadIdx.x;
    unsigned v=(unsigned)at*1664525u+1013904223u+seed*2246822519u;
    float key=seed?(float)((int)((v>>12)%1024)-512)/256.0f:0;
    float query=(float)((int)((v>>11)%1024)-512)/256.0f;
    if (seed>=5) { key=scalbnf(key,(int)((v>>24)%11)-6);query=scalbnf(query,(int)((v>>22)%13)-7); }
    if (at<(size_t)a.capacity*128) ((__nv_bfloat16*)a.keys.data)[at]=__float2bfloat16_rn(key);
    if (at<(size_t)((a.capacity+3)/4)*128) ((__nv_bfloat16*)a.pooled.data)[at]=__float2bfloat16_rn((float)((int)((v>>14)%512)-256)/128.0f);
    if (at<(size_t)a.rows*4*128) ((__nv_bfloat16*)a.queries.data)[at]=__float2bfloat16_rn(query);
    if (at<128) ((float*)a.scale.data)[at]=1.0f+(float)((int)(at%13)-6)/32.0f;
    if (at<32) ((float*)a.inv_freq.data)[at]=(float)pow(10000000.0,-(double)at/32.0);
    if (a.rope_mode==LIE_QSA_ROPE_AXES && at<(size_t)a.capacity*3) {
        unsigned p=at/3,axis=at%3;((int*)a.rope.data)[at]=axis==0?(int)p:(int)(p/(axis+1));
    }
}
__global__ void pool(lie_cuda_qsa_score_args a) {
    if (threadIdx.x) return;unsigned p0=*(const unsigned*)a.position.data,b=p0/4+blockIdx.x,first=b*4;
    if (first+4>p0+a.rows) return;
    float x[128],norm[128];double squares=0;
    for (unsigned d=0;d<128;++d) {
        double sum=0;for (unsigned k=0;k<4;++k) sum+=__bfloat162float(((const __nv_bfloat16*)a.keys.data)[(size_t)(first+k)*128+d]);
        x[d]=bf(sum/4);squares+=(double)x[d]*x[d];
    }
    double inv=1/sqrt(squares/128+a.epsilon);
    for (unsigned d=0;d<128;++d) norm[d]=bf(x[d]*inv*((const float*)a.scale.data)[d]);
    for (unsigned d=0;d<128;++d) {
        double value=norm[d];
        if (d<64) {
            unsigned j=d%32,axis=j%3==1 && j<3*a.section_h?1:j%3==2 && j<3*a.section_w?2:0;
            int pos=(int)first;if (a.rope_mode==1) pos+=*(const int*)a.delta.data;
            if (a.rope_mode==2) pos=((const int*)a.rope.data)[(size_t)first*3+axis];
            /* Rotary angle is F32 before the transcendental in the contract. */
            float angle=__fmul_rn((float)pos,((const float*)a.inv_freq.data)[j]);
            value=(double)norm[d]*cos((double)angle)+(d<32?-1:1)*(double)norm[d<32?d+32:d-32]*sin((double)angle);
        }
        ((__nv_bfloat16*)a.pooled.data)[(size_t)b*128+d]=__float2bfloat16_rn((float)value);
    }
}
__global__ void score(lie_cuda_qsa_score_args a,unsigned stride) {
    unsigned r=blockIdx.x,b=blockIdx.y*128+threadIdx.x,complete=(*(const unsigned*)a.position.data+r+1)/4;
    if (complete<=a.budget/4 || b>=complete) return;double total=0;
    for (unsigned h=0;h<4;++h) {
        double dot=0;for (unsigned d=0;d<128;++d) dot+=(double)__bfloat162float(((const __nv_bfloat16*)a.queries.data)[((size_t)r*4+h)*128+d])*__bfloat162float(((const __nv_bfloat16*)a.pooled.data)[(size_t)b*128+d]);
        total+=fmax(dot,0.0);
    }
    ((float*)a.scores.data)[(size_t)r*stride+b]=(float)(total/sqrt(128.0));
}
}
extern "C" cudaError_t lie_test_qsa_score_fill(const lie_cuda_qsa_score_args *a,unsigned seed) {
    fill<<<((size_t)a->capacity*128+255)/256,256,0,(cudaStream_t)a->stream>>>(*a,seed);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_qsa_pool_reference(const lie_cuda_qsa_score_args *a) {
    pool<<<a->rows/4+2,1,0,(cudaStream_t)a->stream>>>(*a);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_qsa_score_reference(const lie_cuda_qsa_score_args *a) {
    score<<<dim3(a->rows,((a->context+3)/4+127)/128),128,0,(cudaStream_t)a->stream>>>(*a,(a->capacity+3)/4);return cudaGetLastError();
}
