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
#include "bf16_vector.cuh"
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
template<unsigned STREAMS,bool STORE_UP,unsigned DIMS=0,unsigned LOW=0>
__global__ void __launch_bounds__(THREADS)
upmix(lie_cuda_hc_prefill_upmix_args a,const unsigned *guard) {
    if(*guard)return;
    // Original complete MMA -> BF16 blocked conversion uses the retired stage
    // arena. Keep its existing declared extent; no compiled footprint claim.
    __shared__ __align__(128) unsigned char stages[SHARED];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,wm=warp/WN,wn=warp%WN;
    const int dims=DIMS?DIMS:a.dims,K=LOW?LOW:a.low;
    const int M=a.rows,N=dims*STREAMS,KG=K/32,m0=blockIdx.x*BM,dim0=blockIdx.y*BN;
    float total[NT][4]={};
#pragma unroll
    for(unsigned stream=0;stream<STREAMS;++stream) {
        const int n0=stream*dims+dim0;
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
        // hc_upmix.py explicitly converts acc.to(BF16) from MMA to
        // BlockedLayout([1,4],[4,8],[8,1]). Publish every original MMA pair,
        // including padded rows, before any blocked producer reads the tile.
        B *projected=(B*)stages;
#pragma unroll
        for(int j=0;j<NT;++j)for(int h=0;h<2;++h) {
            int row=wm*16+(lane>>2)+h*8,col=wn*32+j*8+(lane&3)*2,e=h*2;
            ((unsigned*)projected)[(row*BN+col)/2]=lie_bf16_vector::pack_pair(acc[j][e],acc[j][e+1]);
        }
        __syncthreads();
        const int row=warp*4+(lane>>3),first=(lane&7)*4;
#pragma unroll
        for(int j=0;j<NT;++j) {
            int col=j*32+first;uint2 up=lie_bf16_vector::load_shared4(projected+row*BN+col);
            uint2 norm=make_uint2(0,0);
            if(m0+row<M) {
                size_t at=(size_t)(m0+row)*N+n0+col;
                norm=lie_bf16_vector::load4(buffer<B>(a,LIE_HC_PREFILL_NORMED)+at);
                if constexpr(STORE_UP)lie_bf16_vector::store4(buffer<B>(a,LIE_HC_PREFILL_UP)+at,up);
            }
#pragma unroll
            for(int c=0;c<4;++c)total[j][c]=__fadd_rn(total[j][c],
                bf(__fmul_rn(sigmoid(lie_bf16_vector::component(up,c)),lie_bf16_vector::component(norm,c))));
        }
        // Every blocked reader retires before the next stream reuses stages.
        __syncthreads();
    }
    const int row=warp*4+(lane>>3),first=(lane&7)*4;
#pragma unroll
    for(int j=0;j<NT;++j) {
        float mixed[4];B rounded[4];
#pragma unroll
        for(int c=0;c<4;++c) {
            rounded[c]=__float2bfloat16_rn(__fmul_rn(total[j][c],1.f/STREAMS));
            mixed[c]=__bfloat162float(rounded[c]);
        }
        if(m0+row<M)lie_bf16_vector::store4(buffer<B>(a,LIE_HC_PREFILL_MIXED)+(size_t)(m0+row)*dims+dim0+j*32+first,
            lie_bf16_vector::pack4(rounded));
        // Original grouped layout [1,1,4]/[4,1,8]/[8,1,1] retains these
        // four adjacent registers per lane; eight lanes own each group32.
        float sum=lie_hc_reduction::sum32_four(mixed);
        if(!(lane&7) && m0+row<M)buffer<float>(a,LIE_HC_PREFILL_SUMS)[(size_t)(m0+row)*(dims/32)+dim0/32+j]=sum;
    }
}
template<bool STORE_UP>
void launch(const lie_cuda_hc_prefill_upmix_args &a,const unsigned *guard) {
    dim3 grid((a.rows+BM-1)/BM,a.dims/BN);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.streams==4 && a.dims==2560 && a.low==320) {
        upmix<4,STORE_UP,2560,320><<<grid,THREADS,0,stream>>>(a,guard);return;
    }
#define STREAM(n) case n:upmix<n,STORE_UP><<<grid,THREADS,0,stream>>>(a,guard);break
    switch(a.streams) {STREAM(1);STREAM(2);STREAM(4);STREAM(8);}
#undef STREAM
}
}
extern "C" lie_status lie_cuda_hc_prefill_upmix_guard_enqueue(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status status=lie_cuda_hc_prefill_upmix_validate(a,guard,e);if(status!=LIE_OK)return status;
    if(a->store_up)launch<true>(*a,(const unsigned*)guard.data);
    else launch<false>(*a,(const unsigned*)guard.data);
    cudaError_t code=cudaGetLastError();if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA prefill HC upmix failed: %s; drain stream",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
