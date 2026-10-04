// SPDX-License-Identifier: MIT AND Apache-2.0
// Original32x128/eight-warp ordered HC prefill upmix from tensorfold v0.6.1,
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788, qwen4_exp/cuda/hc_upmix.py.
// Retain third_party/tensorfold-v061-path/LICENSE and NOTICE (Apache-2.0).
// CUDA MMA/staging ancestry: qmm_prefill.cu/qmm_frag.cuh (MIT), TensorFold
// 191188075bca56a7c71074a79375eb4c1cb22e1c; third_party/TensorFold-LICENSE.
// C17 checked spans, guard and lifetime boundary: Synapse contributors (MIT).
#include "lie/cuda_hc_prefill.h"
#include "qmm_frag.cuh"
#include "hc_reduce.cuh"
#include <cstdio>
namespace {
using B=__nv_bfloat16;
using namespace qmm_frag;
constexpr int BM=32,BN=128,WM=2,WN=4,THREADS=256,NT=4,STAGES=2;
constexpr int X=BM*32*2,W=BN*32/2,S=BN*2,STAGE=X+W+S*2;
constexpr int SHARED=STAGES*STAGE>BM*BN*4?STAGES*STAGE:BM*BN*4;
__device__ __forceinline__ unsigned fma2(unsigned q,unsigned scale,unsigned bias) {
    unsigned value;asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(q),"r"(scale),"r"(bias));return value;
}
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) {
    float y=-x*0x1.715476p+0f,z,answer;
    asm("ex2.approx.f32 %0, %1;" : "=f"(z) : "f"(y));
    asm("div.full.f32 %0, %1, %2;" : "=f"(answer) : "f"(1.f),"f"(1.f+z));return bf(answer);
}
template<typename T> __device__ T *buffer(const lie_cuda_hc_prefill_upmix_args &a,unsigned i) { return (T*)a.buffers[i].data; }
template<bool STORE_UP> __global__ void __launch_bounds__(THREADS)
upmix(lie_cuda_hc_prefill_upmix_args a,const unsigned *guard) {
    if(*guard)return;
    // Staging and the complete F32 mix tile have non-overlapping lifetimes.
    __shared__ __align__(128) unsigned char stages[SHARED];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,wm=warp/WN,wn=warp%WN;
    const int M=a.rows,N=a.dims*a.streams,K=a.low,KG=K/32,m0=blockIdx.x*BM,dim0=blockIdx.y*BN;
    float total[NT][4]={};
    for(unsigned stream=0;stream<a.streams;++stream) {
        const int n0=stream*a.dims+dim0;
        auto load=[&](int stage,int group) {
            unsigned char *p=stages+stage*STAGE;
            for(int c=tid;c<BM*4;c+=THREADS) {
                int row=c/4,ch=c%4;
                cp16z(p+row*64+swz<4>(row,ch)*16,
                      buffer<B>(a,LIE_HC_PREFILL_ACT)+(size_t)min(m0+row,M-1)*K+group*32+ch*8,m0+row<M);
            }
            for(int c=tid;c<W/16;c+=THREADS) {
                int tile=c/64,offset=c%64;size_t index=(size_t)(n0/64+tile)*KG+group;
                cp16(p+X+c*16,(const unsigned char*)buffer<unsigned>(a,LIE_HC_PREFILL_WORDS)+index*1024+offset*16);
            }
            for(int c=tid;c<2*(S/16);c+=THREADS) {
                int which=c/(S/16),offset=c%(S/16);
                const B *src=buffer<B>(a,which?LIE_HC_PREFILL_BIASES:LIE_HC_PREFILL_SCALES)+(size_t)group*N+n0+offset*8;
                cp16(p+X+W+which*S+offset*16,src);
            }
        };
        float acc[NT][4]={};load(0,0);commit();
        for(int group=0;group<KG;++group) {
            wait<0>();__syncthreads();
            if(group+1<KG)load((group+1)%STAGES,group+1);
            commit();
            const unsigned char *p=stages+(group%STAGES)*STAGE;
            const unsigned *words=(const unsigned*)(p+X);const unsigned short *scales=(const unsigned short*)(p+X+W);
#pragma unroll
            for(int kt=0;kt<2;++kt) {
                unsigned av[4];int row=wm*16+(lane&7)+((lane>>3)&1)*8,ch=kt*2+(lane>>4);
                ldmatrix4(av,p+row*64+swz<4>(row,ch)*16);
#pragma unroll
                for(int j=0;j<NT;++j) {
                    int col=wn*32+j*8+(lane>>2),k=kt*16+(lane&3)*2;
                    unsigned word=words[col*4+k/8],shift=(k%8)*4,q0=(word>>shift)&255u;
                    word=words[col*4+(k+8)/8];unsigned q1=(word>>shift)&255u;
                    unsigned sv=scales[col]*0x10001u,bv=scales[BN+col]*0x10001u;
                    unsigned b0=fma2(pair((q0&15u)|((q0>>4)<<16),0),sv,bv);
                    unsigned b1=fma2(pair((q1&15u)|((q1>>4)<<16),0),sv,bv);
                    mma(acc[j],av,b0,b1);
                }
            }
            __syncthreads();
        }
        wait<0>();__syncthreads();
#pragma unroll
        for(int j=0;j<NT;++j)for(int h=0;h<2;++h)for(int c=0;c<2;++c) {
            int row=m0+wm*16+(lane>>2)+h*8,col=n0+wn*32+j*8+(lane&3)*2+c,e=h*2+c;
            if(row<M) {
                size_t at=(size_t)row*N+col;float up=bf(acc[j][e]);
                if constexpr(STORE_UP)buffer<B>(a,LIE_HC_PREFILL_UP)[at]=__float2bfloat16_rn(up);
                total[j][e]+=bf(sigmoid(up)*__bfloat162float(buffer<B>(a,LIE_HC_PREFILL_NORMED)[at]));
            }
        }
        __syncthreads();
    }
    float *scratch=(float*)stages;
#pragma unroll
    for(int j=0;j<NT;++j)for(int h=0;h<2;++h)for(int c=0;c<2;++c) {
        int row=wm*16+(lane>>2)+h*8,col=wn*32+j*8+(lane&3)*2+c;float value=bf(total[j][h*2+c]/a.streams);
        scratch[row*BN+col]=value;
        if(m0+row<M)buffer<B>(a,LIE_HC_PREFILL_MIXED)[(size_t)(m0+row)*a.dims+dim0+col]=__float2bfloat16_rn(value);
    }
    __syncthreads();
    for(int at=warp;at<BM*4;at+=8) {
        int row=at/4,group=at%4;
        float sum=lie_hc_reduction::sum32_leader(scratch[row*BN+group*32+lane]);
        if(!lane && m0+row<M)buffer<float>(a,LIE_HC_PREFILL_SUMS)[(size_t)(m0+row)*(a.dims/32)+dim0/32+group]=sum;
    }
}
}
extern "C" lie_status lie_cuda_hc_prefill_upmix_guard_enqueue(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status status=lie_cuda_hc_prefill_upmix_validate(a,guard,e);if(status!=LIE_OK)return status;
    dim3 grid((a->rows+BM-1)/BM,a->dims/BN);cudaStream_t stream=(cudaStream_t)a->stream;
    if(a->store_up)upmix<true><<<grid,THREADS,0,stream>>>(*a,(const unsigned*)guard.data);
    else upmix<false><<<grid,THREADS,0,stream>>>(*a,(const unsigned*)guard.data);
    cudaError_t code=cudaGetLastError();if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA prefill HC upmix failed: %s; drain stream",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
