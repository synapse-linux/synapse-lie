// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold qwen4_exp/cuda/qmm.py HC down/upmix,
// initial MIT commit 191188075bca56a7c71074a79375eb4c1cb22e1c; current
// selected constants follow v0.6.1 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Copyright (c) 2026 TensorFold contributors; retain TensorFold-LICENSE and
// third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Current source is unrun.
// C17 spans, preserved intermediate buffers and launch wrappers: Synapse.
#include "cuda_hc_internal.h"
#include "hc_reduce.cuh"
#include "qmm_frag.cuh"
#include <cstdio>
namespace {
using B=__nv_bfloat16;
using namespace qmm_frag;
constexpr int BM=16,THREADS=128,STAGES=3;
template<int BN> struct Stage {
    static constexpr int X=BM*64,W=BN*16,S=BN*2,XS=BM*4;
    static constexpr int BYTES=X+W+2*S+XS;
};
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
using lie_hc_reduction::sum32_leader;
template<typename T> __device__ T *buffer(const lie_cuda_hc_args &a,unsigned i) { return (T*)a.buffers[i].data; }

// The weights stay in the already owned 64-column B-fragment layout. Down
// slices fit within one stream; every output follows the old MMA/FMA order.
template<bool GUARDED,unsigned STREAMS=0,unsigned DIMS=0,unsigned LOW=0,unsigned PARTS=0,int INJECT=-1>
__global__ void __launch_bounds__(THREADS)
fused_down(lie_cuda_hc_args a,unsigned parts,float reciprocal_dims,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    using T=Stage<64>;
    __shared__ __align__(128) unsigned char stages[STAGES*T::BYTES];
    __shared__ float inv[BM];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const unsigned streams=STREAMS?STREAMS:a.streams,dims=DIMS?DIMS:a.dims,low=LOW?LOW:a.low;
    const unsigned inject=INJECT<0?a.has_inject:(unsigned)INJECT,slices=PARTS?PARTS:parts;
    const int M=a.rows,N=low+inject*streams,K=dims*streams,KG=K/32;
    const int n0=blockIdx.x*64,slice=blockIdx.z,per=KG/slices,g0=slice*per;
    const int st=g0*32/dims,npad=(N+127)/128*128;
    if (tid<BM) {
        float total=0;
        if (tid<M) for (unsigned c=0;c<dims/256;++c)
            total=__fadd_rn(total,buffer<float>(a,LIE_HC_PSS)[((size_t)tid*(dims/256)+c)*streams+st]);
        inv[tid]=tid<M?lie_hc_reduction::inverse_rms(total,reciprocal_dims,a.epsilon):0.f;
    }
    __syncthreads();
    auto load=[&](int stage,int g) {
        unsigned char *p=stages+stage*T::BYTES;
        B *px=(B*)p;float *sums=(float*)(p+T::X+T::W+2*T::S);
        // A complete warp handles each group32, including padded rows. Match
        // the existing butterfly exactly and write each normalized group once.
        for (int at=tid;at<BM*32;at+=THREADS) {
            int row=at/32,ch=lane/8;float v=0;
            if (row<M) {
                size_t pos=(size_t)row*K+g*32+lane;
                v=bf(__fmul_rn(__fmul_rn(__bfloat162float(buffer<B>(a,LIE_HC_H)[pos]),inv[row]),
                    buffer<float>(a,LIE_HC_SCALE)[g*32+lane]));
                if (!n0) buffer<B>(a,LIE_HC_NORMED)[pos]=__float2bfloat16_rn(v);
            }
            px[row*32+swz<4>(row,ch)*8+lane%8]=__float2bfloat16_rn(v);
            float sum=sum32_leader(v);
            if (!lane) {
                sums[row]=sum;
                if (!n0 && row<M) buffer<float>(a,LIE_HC_NORM_SUMS)[(size_t)row*KG+g]=sum;
            }
        }
        for (int c=tid;c<T::W/16;c+=THREADS) {
            size_t tile=(size_t)(n0/64)*KG+g;
            cp16(p+T::X+c*16,(const unsigned char*)buffer<unsigned>(a,LIE_HC_DOWN_WORDS)+tile*1024+c*16);
        }
        for (int c=tid;c<2*(T::S/16);c+=THREADS) {
            int which=c/(T::S/16),off=c%(T::S/16);
            const B *src=buffer<B>(a,which?LIE_HC_DOWN_BIASES:LIE_HC_DOWN_SCALES)+(size_t)g*npad+n0+off*8;
            cp16(p+T::X+T::W+which*T::S+off*16,src);
        }
    };
    float acc[2][4]={};
    for (int s=0;s<STAGES-1;++s) { if (s<per) load(s,g0+s);commit(); }
    for (int it=0;it<per;++it) {
        wait<STAGES-2>();__syncthreads();
        int next=it+STAGES-1;if (next<per) load(next%STAGES,g0+next);commit();
        const unsigned char *p=stages+(it%STAGES)*T::BYTES;
        const unsigned *pw=(const unsigned*)(p+T::X);
        const B *ps=(const B*)(p+T::X+T::W);const float *xs=(const float*)(p+T::X+T::W+2*T::S);
        unsigned words[2]={pw[(warp*2)*32+lane],pw[(warp*2+1)*32+lane]};float dot[2][4];
        for (int kt=0;kt<2;++kt) {
            unsigned av[4];int row=(lane&7)+((lane>>3)&1)*8,ch=kt*2+(lane>>4);
            ldmatrix4(av,p+row*64+swz<4>(row,ch)*16);
            for (int j=0;j<2;++j) {
                unsigned b0=pair(words[j],kt*8),b1=pair(words[j],kt*8+4);
                if (!kt) mma0(dot[j],av,b0,b1);else mma(dot[j],av,b0,b1);
            }
        }
        for (int j=0;j<2;++j) {
            int col=warp*16+j*8+(lane&3)*2;
            B *sp=(B*)ps+col,*bp=(B*)ps+64+col;
            float sv[2]={__bfloat162float(sp[0]),__bfloat162float(sp[1])};
            float bv[2]={__bfloat162float(bp[0]),__bfloat162float(bp[1])};
            for (int e=0;e<4;++e)
                acc[j][e]=__fmaf_rn(xs[(lane>>2)+(e>>1)*8],bv[e&1],__fmaf_rn(dot[j][e],sv[e&1],acc[j][e]));
        }
    }
    wait<0>();__syncthreads();
    for (int j=0;j<2;++j) for (int h=0;h<2;++h) {
        int row=(lane>>2)+h*8,col=n0+warp*16+j*8+(lane&3)*2;
        if (row<M) for (int c=0;c<2;++c) if (col+c<N)
            buffer<float>(a,LIE_HC_DOWN)[((size_t)slice*M+row)*N+col+c]=acc[j][h*2+c];
    }
}

// One block covers the same 32 dimensions of every stream. Up projection and
// ordered BF16 stream mixing share registers; UP remains a valid scratch output.
template<bool GUARDED,unsigned STREAMS=0,unsigned DIMS=0,unsigned LOW=0>
__global__ void __launch_bounds__(THREADS)
fused_upmix(lie_cuda_hc_args a,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    using T=Stage<32>;
    __shared__ __align__(128) unsigned char stages[STAGES*T::BYTES];
    const unsigned streams=STREAMS?STREAMS:a.streams,dims=DIMS?DIMS:a.dims;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,M=a.rows,N=dims*streams,K=LOW?LOW:a.low,KG=K/32;
    const int dim0=blockIdx.x*32;float total[4]={};
    #pragma unroll
    for (unsigned st=0;st<streams;++st) {
        const int n0=st*dims+dim0;
        auto load=[&](int stage,int g) {
            unsigned char *p=stages+stage*T::BYTES;
            for (int c=tid;c<BM*4;c+=THREADS) {
                int row=c/4,ch=c%4;
                cp16z(p+row*64+swz<4>(row,ch)*16,buffer<B>(a,LIE_HC_ACT)+(size_t)min(row,M-1)*K+g*32+ch*8,row<M);
            }
            for (int c=tid;c<T::W/16;c+=THREADS) {
                size_t tile=(size_t)(n0/64)*KG+g;
                cp16(p+T::X+c*16,(const unsigned char*)buffer<unsigned>(a,LIE_HC_UP_WORDS)+tile*1024+(n0%64)*16+c*16);
            }
            for (int c=tid;c<2*(T::S/16);c+=THREADS) {
                int which=c/(T::S/16),off=c%(T::S/16);
                const B *src=buffer<B>(a,which?LIE_HC_UP_BIASES:LIE_HC_UP_SCALES)+(size_t)g*N+n0+off*8;
                cp16(p+T::X+T::W+which*T::S+off*16,src);
            }
            float *xs=(float*)(p+T::X+T::W+2*T::S);
            for (int row=tid;row<BM;row+=THREADS)
                cp4(xs+row,buffer<float>(a,LIE_HC_ACT_SUMS)+(size_t)min(row,M-1)*KG+g);
        };
        float acc[4]={};
        for (int s=0;s<STAGES-1;++s) { if (s<KG) load(s,s);commit(); }
        for (int it=0;it<KG;++it) {
            wait<STAGES-2>();__syncthreads();
            int next=it+STAGES-1;if (next<KG) load(next%STAGES,next);commit();
            const unsigned char *p=stages+(it%STAGES)*T::BYTES;
            unsigned word=((const unsigned*)(p+T::X))[warp*32+lane];float dot[4];
            for (int kt=0;kt<2;++kt) {
                unsigned av[4];int row=(lane&7)+((lane>>3)&1)*8,ch=kt*2+(lane>>4);
                ldmatrix4(av,p+row*64+swz<4>(row,ch)*16);
                unsigned b0=pair(word,kt*8),b1=pair(word,kt*8+4);
                if (!kt) mma0(dot,av,b0,b1);else mma(dot,av,b0,b1);
            }
            int col=warp*8+(lane&3)*2;
            const B *sp=(const B*)(p+T::X+T::W)+col,*bp=sp+32;
            const float *xs=(const float*)(p+T::X+T::W+2*T::S);
            for (int e=0;e<4;++e)
                acc[e]=__fmaf_rn(xs[(lane>>2)+(e>>1)*8],__bfloat162float(bp[e&1]),__fmaf_rn(dot[e],__bfloat162float(sp[e&1]),acc[e]));
        }
        wait<0>();__syncthreads();
        for (int h=0;h<2;++h) for (int c=0;c<2;++c) {
            int row=(lane>>2)+h*8,col=n0+warp*8+(lane&3)*2+c,e=h*2+c;
            if (row<M) {
                size_t pos=(size_t)row*N+col;float up=bf(acc[e]);
                buffer<B>(a,LIE_HC_UP)[pos]=__float2bfloat16_rn(up);
                float gate=bf(1.f/(1.f+__expf(-up)));
                total[e]=__fadd_rn(total[e],bf(__fmul_rn(gate,__bfloat162float(buffer<B>(a,LIE_HC_NORMED)[pos]))));
            }
        }
        // No stage is reused for the next stream until all readers finish.
        __syncthreads();
    }
    float *mixed=(float*)stages;
    for (int h=0;h<2;++h) for (int c=0;c<2;++c) {
        int row=(lane>>2)+h*8,col=warp*8+(lane&3)*2+c;float value=bf(total[h*2+c]/streams);
        mixed[row*32+col]=value;
        if (row<M) buffer<B>(a,LIE_HC_MIXED)[(size_t)row*dims+dim0+col]=__float2bfloat16_rn(value);
    }
    __syncthreads();
    for (int row=warp;row<BM;row+=4) {
        float sum=sum32_leader(mixed[row*32+lane]);
        if (!lane && row<M) buffer<float>(a,LIE_HC_MIX_SUMS)[(size_t)row*(dims/32)+dim0/32]=sum;
    }
}
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA fused HC failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
template<bool GUARDED>
lie_status down_launch(const lie_cuda_hc_args &a,unsigned parts,const unsigned *guard,lie_error *e) {
    dim3 grid((a.low+a.has_inject*a.streams+63)/64,1,parts);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.dims==2560 && a.streams==4 && a.low==320 && parts==32) {
        if(a.has_inject)fused_down<GUARDED,4,2560,320,32,1><<<grid,THREADS,0,stream>>>(a,parts,1.f/2560.f,guard);
        else fused_down<GUARDED,4,2560,320,32,0><<<grid,THREADS,0,stream>>>(a,parts,1.f/2560.f,guard);
    } else fused_down<GUARDED><<<grid,THREADS,0,stream>>>(a,parts,1.f/(float)a.dims,guard);
    return result(cudaGetLastError(),e);
}
template<bool GUARDED>
lie_status up_launch(const lie_cuda_hc_args &a,const unsigned *guard,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.dims==2560 && a.streams==4 && a.low==320)
        fused_upmix<GUARDED,4,2560,320><<<a.dims/32,THREADS,0,stream>>>(a,guard);
    else fused_upmix<GUARDED><<<a.dims/32,THREADS,0,stream>>>(a,guard);
    return result(cudaGetLastError(),e);
}
}
extern "C" lie_status lie_cuda_hc_norm_down(const lie_cuda_hc_args *a,uint32_t parts,lie_error *e) {
    return down_launch<false>(*a,parts,nullptr,e);
}
extern "C" lie_status lie_cuda_hc_norm_down_guard(const lie_cuda_hc_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    return down_launch<true>(*a,parts,(const unsigned*)guard.data,e);
}
extern "C" lie_status lie_cuda_hc_up_mix(const lie_cuda_hc_args *a,lie_error *e) {
    return up_launch<false>(*a,nullptr,e);
}
extern "C" lie_status lie_cuda_hc_up_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    return up_launch<true>(*a,(const unsigned*)guard.data,e);
}
