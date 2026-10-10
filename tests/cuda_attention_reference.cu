// SPDX-License-Identifier: MIT
// Synthetic fixtures and independent FP64 attention oracle, no model payload.
#include "lie/cuda_attention.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
namespace {
using bf16=__nv_bfloat16;
__device__ unsigned mix(unsigned x) { x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16); }
__device__ float random(unsigned i,unsigned seed) { return ((int)(mix(i+seed*31337u)%1025)-512)*0.001953125f; }
__global__ void fill(lie_cuda_attention_args a,lie_cuda_attn_gate_args g,unsigned seed) {
    size_t i=(size_t)blockIdx.x*256+threadIdx.x,stride=(size_t)gridDim.x*256;
    for (size_t j=i;j<(size_t)a.capacity*512;j+=stride) {
        if (a.bits) {
            ((signed char*)a.k.data)[j]=seed?(signed char)(mix((unsigned)j+seed)&255):0;
            ((signed char*)a.v.data)[j]=seed?(signed char)(mix((unsigned)j+seed+31)&255):0;
        } else {
            ((bf16*)a.k.data)[j]=__float2bfloat16_rn(seed?random((unsigned)j,seed):0);
            ((bf16*)a.v.data)[j]=__float2bfloat16_rn(seed?random((unsigned)j,seed+1):0);
        }
    }
    if (a.bits) for (size_t j=i;j<(size_t)a.capacity*16;j+=stride) {
        float k=seed?ldexpf(0.75f+(mix((unsigned)j)%129)*0.001953125f,(int)(mix((unsigned)j+4)%5)-2):0;
        float v=seed?ldexpf(0.75f+(mix((unsigned)j+2)%129)*0.001953125f,(int)(mix((unsigned)j+6)%5)-2):0;
        ((__half*)a.k_scales.data)[j]=__float2half_rn(k);((__half*)a.v_scales.data)[j]=__float2half_rn(v);
    }
    for (size_t j=i;j<(size_t)a.rows*6144;j+=stride) ((bf16*)a.q.data)[j]=__float2bfloat16_rn(seed?random((unsigned)j,seed+2)*(seed==4?16.0f:1.0f):0);
    for (size_t j=i;j<(size_t)a.rows*13952;j+=stride) {
        unsigned d=j%13952;float x=d<12288 && d%512>=256?random((unsigned)j,seed+3)*8:CUDART_NAN_F;
        ((bf16*)g.projected.data)[j]=__float2bfloat16_rn(x);
    }
}
// BF16 caches only. FP64 QK and PV products; tiled softmax retains BF16 P
// and chunk boundaries but does not share production MMA/reduction code.
__global__ void oracle(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x,h=blockIdx.y,d=threadIdx.x,hk=h/12,n=((const int*)a.counts.data)[r];
    bool sparse=((const int*)a.sparse.data)[r]!=0;
    __shared__ double scores[64],probs[64],m,l,alpha;double mo=-CUDART_INF,lo=0,oo=0;
    for (unsigned c=0;c<(n+511)/512;++c) {
        if (!d) { m=-CUDART_INF;l=0; }__syncthreads();double o=0;
        for (unsigned base=c*512;base<min(n,(c+1)*512);base+=64) {
            if (d<64) {
                double sc=-CUDART_INF;
                if (base+d<n) {
                    unsigned token=sparse?((const int*)a.ids.data)[(size_t)r*2052+base+d]:base+d;sc=0;
                    for (unsigned j=0;j<256;++j) sc+=(double)__bfloat162float(((const bf16*)a.q.data)[((size_t)r*24+h)*256+j])*__bfloat162float(((const bf16*)a.k.data)[((size_t)token*2+hk)*256+j]);
                    sc*=0.0625;
                }
                scores[d]=sc;
            }
            __syncthreads();
            if (!d) {
                double next=m;for (unsigned j=0;j<64;++j) next=fmax(next,scores[j]);alpha=m==-CUDART_INF?0:exp(m-next);m=next;
                double sum=0;for (unsigned j=0;j<64;++j) { double p=base+j<n?exp(scores[j]-m):0;sum+=p;probs[j]=__bfloat162float(__float2bfloat16_rn((float)p)); }l=l*alpha+sum;
            }
            __syncthreads();o*=alpha;
            for (unsigned j=0;j<64 && base+j<n;++j) {
                unsigned token=sparse?((const int*)a.ids.data)[(size_t)r*2052+base+j]:base+j;
                o+=probs[j]*__bfloat162float(((const bf16*)a.v.data)[((size_t)token*2+hk)*256+d]);
            }
            __syncthreads();
        }
        double next=fmax(mo,m),x=mo==-CUDART_INF?0:exp(mo-next),y=exp(m-next);oo=oo*x+o*y;lo=lo*x+l*y;mo=next;__syncthreads();
    }
    ((bf16*)a.out.data)[((size_t)r*24+h)*256+d]=__float2bfloat16_rn((float)(oo/lo));
}
__global__ void compare(const unsigned char *a,const unsigned char *b,size_t n,unsigned long long *o) {
    for (size_t i=(size_t)blockIdx.x*256+threadIdx.x;i<n;i+=(size_t)gridDim.x*256) if (a[i]!=b[i]) { atomicMin(o,(unsigned long long)i);atomicAdd(o+1,1ull); }
}
__global__ void score_fill(float *scores,unsigned rows,unsigned nb) {
    for (size_t i=(size_t)blockIdx.x*256+threadIdx.x;i<(size_t)rows*nb;i+=(size_t)gridDim.x*256) scores[i]=(float)(mix((unsigned)i)%1048576)*0.00000095367431640625f;
}
}
extern "C" cudaError_t lie_test_attention_fill(const lie_cuda_attention_args *a,const lie_cuda_attn_gate_args *g,unsigned seed) { fill<<<256,256,0,(cudaStream_t)a->stream>>>(*a,*g,seed);return cudaGetLastError(); }
extern "C" cudaError_t lie_test_attention_oracle(const lie_cuda_attention_args *a) { oracle<<<dim3(a->rows,24),256,0,(cudaStream_t)a->stream>>>(*a);return cudaGetLastError(); }
extern "C" cudaError_t lie_test_attention_compare(const void *a,const void *b,size_t n,void *o,cudaStream_t s) { compare<<<256,256,0,s>>>((const unsigned char*)a,(const unsigned char*)b,n,(unsigned long long*)o);return cudaGetLastError(); }
extern "C" cudaError_t lie_test_attention_scores(void *p,unsigned rows,unsigned nb,cudaStream_t s) { score_fill<<<256,256,0,s>>>((float*)p,rows,nb);return cudaGetLastError(); }
