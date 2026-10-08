// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold qwen4_exp/cuda/qmm.py HC down/upmix,
// initial MIT commit 191188075bca56a7c71074a79375eb4c1cb22e1c; current
// selected constants follow v0.6.1 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Copyright (c) 2026 TensorFold contributors; retain TensorFold-LICENSE and
// third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Current source is unrun.
// C17 spans, preserved intermediate buffers and launch wrappers: Synapse.
// Original tiled dispatch now selects hc_tiled.cuh. Bodies below instantiate
// the separate fragment path; their static guard rejects a tiled instantiation.
#include "cuda_hc_internal.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include "qmm_frag.cuh"
#include "qmm_tiled_operand.cuh"
#include "hc_tiled.cuh"
#include "triton_f32.cuh"
#include <cstdio>
namespace {
using B=__nv_bfloat16;
using namespace qmm_frag;
constexpr int BM=16,THREADS=128,STAGES=3;
template<int BN,bool PARAMETERS=true,bool SUMS=true> struct Stage {
    static constexpr int X=BM*64,W=BN*16,S=PARAMETERS?BN*2:0,XS=SUMS?BM*4:0;
    static constexpr int BYTES=X+W+2*S+XS;
};
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
template<typename T> __device__ T *buffer(const lie_cuda_hc_args &a,unsigned i) { return (T*)a.buffers[i].data; }

// Original selected decode borrows raw 64-column tiled weights and unpadded
// parameters. The legacy fragment representation remains separately selected.
// Down slices fit within one stream; ordered group MMA/FMA remains unchanged.
template<bool GUARDED,bool TILED=false,unsigned STREAMS=0,unsigned DIMS=0,unsigned LOW=0,unsigned PARTS=0,int INJECT=-1>
__global__ void __launch_bounds__(THREADS)
fused_down(lie_cuda_hc_args a,unsigned parts,float reciprocal_dims,const unsigned *guard) {
    static_assert(!TILED,"Original tiled HC decode uses the paired-input executor");
    if constexpr (GUARDED) { if (*guard) return; }
    using T=Stage<64,!TILED>;
    __shared__ __align__(128) unsigned char stages[STAGES*T::BYTES];
    __shared__ float inv[BM];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const unsigned streams=STREAMS?STREAMS:a.streams,dims=DIMS?DIMS:a.dims,low=LOW?LOW:a.low;
    const unsigned inject=INJECT<0?a.has_inject:(unsigned)INJECT,slices=PARTS?PARTS:parts;
    const int M=a.rows,N=low+inject*streams,K=dims*streams,KG=K/32;
    const int n0=(TILED?blockIdx.y:blockIdx.x)*64,slice=blockIdx.z,per=KG/slices,g0=slice*per;
    // Original selected SHAPES16 uses GPI2: five iterations of two groups.
    // Generic shapes retain their preceding single-group dispatch.
    constexpr int GPI=DIMS==2560 && STREAMS==4 && LOW==320 && PARTS==32?2:1;
    const int st=g0*32/dims,npad=TILED?N:(N+127)/128*128;
    if (tid<BM) {
        float total=0;
        if (tid<M) for (unsigned c=0;c<dims/256;++c)
            total=__fadd_rn(total,buffer<float>(a,LIE_HC_PSS)[((size_t)tid*(dims/256)+c)*streams+st]);
        // Original masked PSS contributes zero for padded rows, while their
        // inverse is still computed from epsilon before masked tensor work.
        inv[tid]=lie_hc_reduction::inverse_rms(total,reciprocal_dims,a.epsilon);
    }
    __syncthreads();
    auto load=[&](int stage,int g) {
        unsigned char *p=stages+stage*T::BYTES;
        B *px=(B*)p;float *sums=(float*)(p+T::X+T::W+2*T::S);
        // Complete BMx32 producer: four adjacent values per lane, eight
        // lanes per row. The same rounded BF16 supplies NORMED, MMA and XS.
        const int row=warp*4+(lane>>3),first=(lane&7)*4;
        uint2 hidden=make_uint2(0,0);
        if(row<M)hidden=lie_bf16_vector::load4(buffer<B>(a,LIE_HC_H)+(size_t)row*K+g*32+first);
        const float4 scale=lie_bf16_vector::load_float4(buffer<float>(a,LIE_HC_SCALE)+g*32+first);
        B normalized[4];float values[4];
        #pragma unroll
        for(int c=0;c<4;++c) {
            normalized[c]=__ushort_as_bfloat16(0);
            if(row<M)normalized[c]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(lie_bf16_vector::component(hidden,c),inv[row]),
                lie_bf16_vector::component(scale,c)));
            values[c]=__bfloat162float(normalized[c]);
        }
        const uint2 packed=lie_bf16_vector::pack4(normalized);
        if(!n0 && row<M)lie_bf16_vector::store4(buffer<B>(a,LIE_HC_NORMED)+(size_t)row*K+g*32+first,packed);
        lie_bf16_vector::store_shared4(px+row*32+swz<4>(row,first/8)*8+first%8,packed);
        const float sum=lie_hc_reduction::sum32_four(values);
        if(!(lane&7)) {
            sums[row]=sum;
            if constexpr(!TILED)if(!n0 && row<M)buffer<float>(a,LIE_HC_NORM_SUMS)[(size_t)row*KG+g]=sum;
        }
        for (int c=tid;c<T::W/16;c+=THREADS) {
            size_t tile=(size_t)(n0/64)*KG+g;
            cp16(p+T::X+c*16,(const unsigned char*)buffer<unsigned>(a,LIE_HC_DOWN_WORDS)+tile*1024+c*16);
        }
        if constexpr(!TILED) {
            for (int c=tid;c<2*(T::S/16);c+=THREADS) {
                int which=c/(T::S/16),off=c%(T::S/16);
                const B *src=buffer<B>(a,which?LIE_HC_DOWN_BIASES:LIE_HC_DOWN_SCALES)+(size_t)g*npad+n0+off*8;
                cp16(p+T::X+T::W+which*T::S+off*16,src);
            }
        }
    };
    float acc[2][4]={};
    for (int s=0;s<STAGES-1;++s) { if (s<per) load(s,g0+s);commit(); }
    for(int i=0;i<per/GPI;++i) {
      #pragma unroll
      for(int jg=0;jg<GPI;++jg) {
        const int it=i*GPI+jg;
        wait<STAGES-2>();__syncthreads();
        int next=it+STAGES-1;if (next<per) load(next%STAGES,g0+next);commit();
        const unsigned char *p=stages+(it%STAGES)*T::BYTES;
        const unsigned *pw=(const unsigned*)(p+T::X);
        const float *xs=(const float*)(p+T::X+T::W+2*T::S);
        float dot[2][4];
        if constexpr(TILED)qmm_tiled_operand::dot_group<2>(p,pw,warp,lane,dot);
        else {
            const unsigned words[2]={pw[(warp*2)*32+lane],pw[(warp*2+1)*32+lane]};
            for (int kt=0;kt<2;++kt) {
                unsigned av[4];int row=(lane&7)+((lane>>3)&1)*8,ch=kt*2+(lane>>4);
                ldmatrix4(av,p+row*64+swz<4>(row,ch)*16);
                for (int j=0;j<2;++j) {
                    const unsigned b0=pair(words[j],kt*8),b1=pair(words[j],kt*8+4);
                    if (!kt) mma0(dot[j],av,b0,b1);else mma(dot[j],av,b0,b1);
                }
            }
        }
        float sv[2][2],bv[2][2];
        #pragma unroll
        for (int j=0;j<2;++j) {
            int col=(TILED?warp*8+j*32:warp*16+j*8)+(lane&3)*2;
            if constexpr(TILED) {
                // Original parameters feed the post-dot affine FMAs, not the
                // dot operand. Keep unpadded global reads out of async stages.
                // Both members of the adjacent pair share the N320/324 mask.
                unsigned sb=0,bb=0;const int global=n0+col;
                if(global<N) {
                    const size_t at=(size_t)(g0+it)*N+global;
                    sb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_DOWN_SCALES)+at);
                    bb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_DOWN_BIASES)+at);
                }
                #pragma unroll
                for(int c=0;c<2;++c) {
                    sv[j][c]=__bfloat162float(lie_bf16_vector::element(sb,c));
                    bv[j][c]=__bfloat162float(lie_bf16_vector::element(bb,c));
                }
            }else {
                const B *sp=(const B*)(p+T::X+T::W)+col,*bp=sp+64;
                #pragma unroll
                for(int c=0;c<2;++c) {sv[j][c]=__bfloat162float(sp[c]);bv[j][c]=__bfloat162float(bp[c]);}
            }
        }
        #pragma unroll
        for (int j=0;j<2;++j) {
            for (int e=0;e<4;++e)
                acc[j][e]=__fmaf_rn(xs[(lane>>2)+(e>>1)*8],bv[j][e&1],__fmaf_rn(dot[j][e],sv[j][e&1],acc[j][e]));
        }
      }
    }
    wait<0>();__syncthreads();
    for (int j=0;j<2;++j) for (int h=0;h<2;++h) {
        int row=(lane>>2)+h*8,col=n0+(TILED?warp*8+j*32:warp*16+j*8)+(lane&3)*2;
        if (row<M) for (int c=0;c<2;++c) if (col+c<N)
            buffer<float>(a,LIE_HC_DOWN)[((size_t)slice*M+row)*N+col+c]=acc[j][h*2+c];
    }
}

// One block covers the same 32 dimensions of every stream. Up projection and
// ordered BF16 stream mixing share registers; only legacy callers materialize UP.
// Full rounded UP and NORMED producers precede gate/product/stream consumers.
template<bool GUARDED,bool TILED=false,unsigned STREAMS=0,unsigned DIMS=0,unsigned LOW=0>
__global__ void __launch_bounds__(THREADS)
fused_upmix(lie_cuda_hc_args a,const unsigned *guard) {
    static_assert(!TILED,"Original tiled HC decode uses the paired-input executor");
    if constexpr (GUARDED) { if (*guard) return; }
    using T=Stage<32,!TILED,!TILED>;
    __shared__ __align__(128) unsigned char stages[STAGES*T::BYTES];
    const unsigned streams=STREAMS?STREAMS:a.streams,dims=DIMS?DIMS:a.dims;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,M=a.rows,N=dims*streams,K=LOW?LOW:a.low,KG=K/32;
    constexpr int GPI=LOW==320?2:1;
    const int dim0=(TILED?blockIdx.y:blockIdx.x)*32;float total[4]={};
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
            if constexpr(!TILED) {
                for (int c=tid;c<2*(T::S/16);c+=THREADS) {
                    int which=c/(T::S/16),off=c%(T::S/16);
                    const B *src=buffer<B>(a,which?LIE_HC_UP_BIASES:LIE_HC_UP_SCALES)+(size_t)g*N+n0+off*8;
                    cp16(p+T::X+T::W+which*T::S+off*16,src);
                }
                float *xs=(float*)(p+T::X+T::W+2*T::S);
                for(int row=tid;row<BM;row+=THREADS) {
                    if(row<M)cp4(xs+row,buffer<float>(a,LIE_HC_ACT_SUMS)+(size_t)row*KG+g);
                    else xs[row]=0.f; // Original masked XS load uses other=0.
                }
            }
        };
        float acc[4]={};
        for (int s=0;s<STAGES-1;++s) { if (s<KG) load(s,s);commit(); }
        for(int i=0;i<KG/GPI;++i) {
          #pragma unroll
          for(int jg=0;jg<GPI;++jg) {
            const int it=i*GPI+jg;
            wait<STAGES-2>();__syncthreads();
            int next=it+STAGES-1;if (next<KG) load(next%STAGES,next);commit();
            const unsigned char *p=stages+(it%STAGES)*T::BYTES;
            const unsigned *pw=(const unsigned*)(p+T::X);float dot[1][4];
            if constexpr(TILED)qmm_tiled_operand::dot_group<1>(p,pw,warp,lane,dot);
            else {
                const unsigned word=pw[warp*32+lane];
                for (int kt=0;kt<2;++kt) {
                    unsigned av[4];int row=(lane&7)+((lane>>3)&1)*8,ch=kt*2+(lane>>4);
                    ldmatrix4(av,p+row*64+swz<4>(row,ch)*16);
                    const unsigned b0=pair(word,kt*8),b1=pair(word,kt*8+4);
                    if (!kt) mma0(dot[0],av,b0,b1);else mma(dot[0],av,b0,b1);
                }
            }
            int col=warp*8+(lane&3)*2;
            float sv[2],bv[2],xs[2]={};
            if constexpr(TILED) {
                const size_t at=(size_t)it*N+n0+col;
                const unsigned sb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_UP_SCALES)+at);
                const unsigned bb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_UP_BIASES)+at);
                #pragma unroll
                for(int c=0;c<2;++c) {
                    sv[c]=__bfloat162float(lie_bf16_vector::element(sb,c));
                    bv[c]=__bfloat162float(lie_bf16_vector::element(bb,c));
                }
                #pragma unroll
                for(int h=0;h<2;++h) {
                    const int row=(lane>>2)+h*8;
                    if(row<M)xs[h]=buffer<float>(a,LIE_HC_ACT_SUMS)[(size_t)row*KG+it];
                }
            }else {
                const B *sp=(const B*)(p+T::X+T::W)+col,*bp=sp+32;
                const float *shared_xs=(const float*)(p+T::X+T::W+2*T::S);
                #pragma unroll
                for(int c=0;c<2;++c) {sv[c]=__bfloat162float(sp[c]);bv[c]=__bfloat162float(bp[c]);}
                #pragma unroll
                for(int h=0;h<2;++h)xs[h]=shared_xs[(lane>>2)+h*8];
            }
            for (int e=0;e<4;++e)
                acc[e]=__fmaf_rn(xs[e>>1],bv[e&1],__fmaf_rn(dot[0][e],sv[e&1],acc[e]));
          }
        }
        wait<0>();__syncthreads();
        B projected[4],product[4];float normed[4],gate[4];
        #pragma unroll
        for(int e=0;e<4;++e)projected[e]=__float2bfloat16_rn(acc[e]);
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int row=(lane>>2)+h*8,col=n0+warp*8+(lane&3)*2;
            unsigned bits=0;
            if(row<M)bits=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_NORMED)+(size_t)row*N+col);
            #pragma unroll
            for(int c=0;c<2;++c)normed[h*2+c]=__bfloat162float(lie_bf16_vector::element(bits,c));
        }
        if constexpr(!TILED) {
            #pragma unroll
            for(int h=0;h<2;++h) {
                const int row=(lane>>2)+h*8,col=n0+warp*8+(lane&3)*2;
                if(row<M)lie_bf16_vector::store2(buffer<B>(a,LIE_HC_UP)+(size_t)row*N+col,
                    lie_bf16_vector::pack2(projected[h*2],projected[h*2+1]));
            }
        }
        #pragma unroll
        for(int e=0;e<4;++e)gate[e]=bf(lie_triton_f32::sigmoid(__bfloat162float(projected[e])));
        #pragma unroll
        for(int e=0;e<4;++e)product[e]=__float2bfloat16_rn(__fmul_rn(gate[e],normed[e]));
        #pragma unroll
        for(int e=0;e<4;++e)
            if((lane>>2)+(e>>1)*8<M)total[e]=__fadd_rn(total[e],__bfloat162float(product[e]));
        // No stage is reused for the next stream until all readers finish.
        __syncthreads();
    }
    // Final BF16 tensor is retained through shared layout conversion. Reuse
    // the retired arena and the existing publication barrier; no new owner.
    B *mixed=(B*)stages;B rounded[4];
    #pragma unroll
    for(int e=0;e<4;++e)rounded[e]=__float2bfloat16_rn(total[e]/streams);
    #pragma unroll
    for(int h=0;h<2;++h) {
        const int row=(lane>>2)+h*8,col=warp*8+(lane&3)*2;
        const unsigned bits=lie_bf16_vector::pack2(rounded[h*2],rounded[h*2+1]);
        lie_bf16_vector::store_shared2(mixed+row*32+col,bits);
        if(row<M)lie_bf16_vector::store2(buffer<B>(a,LIE_HC_MIXED)+(size_t)row*dims+dim0+col,bits);
    }
    __syncthreads();
    const int row=warp*4+(lane>>3),first=(lane&7)*4;float values[4];
    const uint2 bits=lie_bf16_vector::load_shared4(mixed+row*32+first);
    #pragma unroll
    for(int c=0;c<4;++c)values[c]=lie_bf16_vector::component(bits,c);
    const float sum=lie_hc_reduction::sum32_four(values);
    if(!(lane&7) && row<M)buffer<float>(a,LIE_HC_MIX_SUMS)[(size_t)row*(dims/32)+dim0/32]=sum;
}
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA fused HC failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
template<bool GUARDED>
lie_status down_launch(const lie_cuda_hc_args &a,unsigned parts,const unsigned *guard,lie_error *e) {
    const unsigned tiles=(a.low+a.has_inject*a.streams+63)/64;
    const bool tiled=a.weight_layout==LIE_HC_WEIGHT_TILED;
    dim3 grid(tiled?1:tiles,tiled?tiles:1,parts);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.weight_layout==LIE_HC_WEIGHT_TILED) {
        if(a.rows==1) {
            if(a.has_inject)lie_hc_tiled::down<GUARDED,true,true><<<grid,THREADS,0,stream>>>(a,guard);
            else lie_hc_tiled::down<GUARDED,false,true><<<grid,THREADS,0,stream>>>(a,guard);
        } else {
        if(a.has_inject)lie_hc_tiled::down<GUARDED,true><<<grid,THREADS,0,stream>>>(a,guard);
        else lie_hc_tiled::down<GUARDED,false><<<grid,THREADS,0,stream>>>(a,guard);
        }
    }else if(a.dims==2560 && a.streams==4 && a.low==320 && parts==32) {
        if(a.has_inject)fused_down<GUARDED,false,4,2560,320,32,1><<<grid,THREADS,0,stream>>>(a,parts,1.f/2560.f,guard);
        else fused_down<GUARDED,false,4,2560,320,32,0><<<grid,THREADS,0,stream>>>(a,parts,1.f/2560.f,guard);
    } else fused_down<GUARDED><<<grid,THREADS,0,stream>>>(a,parts,1.f/(float)a.dims,guard);
    return result(cudaGetLastError(),e);
}
template<bool GUARDED>
lie_status up_launch(const lie_cuda_hc_args &a,const unsigned *guard,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.weight_layout==LIE_HC_WEIGHT_TILED) {
        if(a.rows==1)lie_hc_tiled::upmix<GUARDED,true><<<dim3(1,a.dims/32),THREADS,0,stream>>>(a,guard);
        else lie_hc_tiled::upmix<GUARDED><<<dim3(1,a.dims/32),THREADS,0,stream>>>(a,guard);
    }
    else if(a.dims==2560 && a.streams==4 && a.low==320)
        fused_upmix<GUARDED,false,4,2560,320><<<a.dims/32,THREADS,0,stream>>>(a,guard);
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
