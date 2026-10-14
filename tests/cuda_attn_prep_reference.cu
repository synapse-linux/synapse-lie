// SPDX-License-Identifier: MIT
// Independent scalar FP64 normalization/rotary oracle and GPU byte comparison.
#include "lie/cuda_attn_prep.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
namespace {
__device__ float bf(double x) { return __bfloat162float(__float2bfloat16_rn((float)x)); }
__global__ void fill(lie_cuda_attn_prep_args a,unsigned seed) {
    size_t at=(size_t)blockIdx.x*256+threadIdx.x;unsigned hash=(unsigned)at*1664525u+1013904223u+seed*2246822519u;
    if (at<(size_t)a.rows*13952) {
        unsigned d=at%13952;float x=seed?(float)((int)((hash>>11)%1024)-512)/256.0f:0;
        if (seed>=3) x=scalbnf(x,(int)((hash>>22)%13)-7);
        if (seed==1 && d>=12800 && d<13312) x=d%256?0:d<13056?1:-1;
        if (d<12288 && d%512>=256) x=__uint_as_float(0x7fc00000u); // Unused gate lanes deliberately poisoned.
        ((__nv_bfloat16*)a.projected.data)[at]=__float2bfloat16_rn(x);
    }
    if (at<256) { ((float*)a.q_scale.data)[at]=1+(float)((int)(at%13)-6)/32;((float*)a.k_scale.data)[at]=1+(float)((int)(at%17)-8)/32; }
    if (at<128) ((float*)a.i_scale.data)[at]=1+(float)((int)(at%11)-5)/32;
    if (at<32) ((float*)a.inv_freq.data)[at]=(float)pow(10000000.0,-(double)at/32);
    if (a.rope_mode==2 && at<(size_t)a.capacity*3) { unsigned p=at/3,axis=at%3;((int*)a.rope.data)[at]=axis?(int)(p/(axis+1)):(int)p; }
}
__global__ void reference(lie_cuda_attn_prep_args a) {
    if (threadIdx.x) return;unsigned r=blockIdx.x,h=blockIdx.y,pos=*(const unsigned*)a.position.data+r;
    const __nv_bfloat16 *p=(const __nv_bfloat16*)a.projected.data+(size_t)r*13952;
    if (h==30) { for (unsigned d=0;d<128;++d) ((__nv_bfloat16*)a.index_keys.data)[(size_t)pos*128+d]=p[13824+d];return; }
    unsigned width=h<26?256:128,src=h<24?h*512:h<26?12288+(h-24)*256:13312+(h-26)*128;
    const float *w=(const float*)(h<24?a.q_scale.data:h<26?a.k_scale.data:a.i_scale.data);
    double ss=0;float x[256];for (unsigned d=0;d<width;++d) { x[d]=__bfloat162float(p[src+d]);ss+=(double)x[d]*x[d]; }
    double inv=1/sqrt(ss/width+a.epsilon);float norm[256];for (unsigned d=0;d<width;++d) norm[d]=bf(x[d]*inv*w[d]);
    for (unsigned d=0;d<width;++d) {
        double value=norm[d];
        if (d<64) {
            unsigned j=d%32,axis=j%3==1 && j<3*a.section_h?1:j%3==2 && j<3*a.section_w?2:0;
            int coord=pos;if (a.rope_mode==1) coord+=*(const int*)a.delta.data;if (a.rope_mode==2) coord=((const int*)a.rope.data)[(size_t)pos*3+axis];
            float angle=__fmul_rn((float)coord,((const float*)a.inv_freq.data)[j]);
            value=(double)norm[d]*cos((double)angle)+(d<32?-1:1)*(double)norm[d<32?d+32:d-32]*sin((double)angle);
        }
        __nv_bfloat16 out=__float2bfloat16_rn((float)value);
        if (h<24) ((__nv_bfloat16*)a.q.data)[((size_t)r*24+h)*256+d]=out;
        else if (h<26) { size_t at=((size_t)pos*2+h-24)*256+d;((__nv_bfloat16*)a.k.data)[at]=out;((__nv_bfloat16*)a.v.data)[at]=p[12800+(h-24)*256+d]; }
        else ((__nv_bfloat16*)a.iq.data)[((size_t)r*4+h-26)*128+d]=out;
    }
}
__global__ void compare(const unsigned *a,const unsigned *b,size_t bytes,size_t lo,size_t hi,bool approx,unsigned long long *result) {
    size_t at=((size_t)blockIdx.x*256+threadIdx.x)*4;if (at>=bytes) return;
    unsigned x=a[at/4],y=b[at/4];bool failed=x!=y;
    if (approx && at>=lo && at<hi) {
        failed=false;
        for (unsigned i=0;i<2;++i) {
            float xv=__uint_as_float(((x>>(i*16))&0xffffu)<<16),yv=__uint_as_float(((y>>(i*16))&0xffffu)<<16);
            float diff=fabsf(xv-yv);failed|=!isfinite(xv) || !isfinite(yv) || diff>0.0078125f*fmaxf(fabsf(yv),0.001f)+1e-6f;
            atomicMax((unsigned*)(result+2),__float_as_uint(diff));
        }
    }
    if (failed) { atomicMin(result,(unsigned long long)at);atomicAdd(result+1,1ull); }
}
}
extern "C" cudaError_t lie_test_attn_fill(const lie_cuda_attn_prep_args *a,unsigned seed) {
    size_t n=(size_t)a->rows*13952;if (a->rope_mode==2 && n<(size_t)a->capacity*3) n=(size_t)a->capacity*3;
    fill<<<(n+255)/256,256,0,(cudaStream_t)a->stream>>>(*a,seed);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_attn_reference(const lie_cuda_attn_prep_args *a) {
    reference<<<dim3(a->rows,31),1,0,(cudaStream_t)a->stream>>>(*a);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_attn_compare(const void *a,const void *b,size_t bytes,size_t lo,size_t hi,int approx,void *result,cudaStream_t stream) {
    compare<<<(bytes/4+255)/256,256,0,stream>>>((const unsigned*)a,(const unsigned*)b,bytes,lo,hi,approx!=0,(unsigned long long*)result);return cudaGetLastError();
}
