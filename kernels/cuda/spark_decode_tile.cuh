// SPDX-License-Identifier: MIT AND Apache-2.0
// Register MMA/ldmatrix helpers and LaneTile geometry from feature/dgx-spark
// 89eb38d9 / TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE} and TensorFold-LICENSE.
// Original GGUF encodings are decomposed by their callers, never repacked here.
#pragma once
#include "qmm_frag.cuh"
#include <mma.h>

namespace lie_spark_decode {
template<bool SWIZZLED>
__device__ __forceinline__ int activation_at(int row,int col,int stride=64) {
    if constexpr(SWIZZLED)
        return row*stride+((col/8)^(row&(stride/8-1)))*8+col%8;
    else return row*stride+col;
}
// Source prefill uses row bands sized for a 12 MiB activation working set.
// Keep 64-bit indexing so valid public shapes cannot overflow the flattened grid.
template<int BM,int BN,bool SOURCE_GROUPED=false>
__device__ __forceinline__ uint2 dense_origin(unsigned m,unsigned n,unsigned k) {
    if constexpr(BM==16&&!SOURCE_GROUPED)return make_uint2(blockIdx.y*BM,blockIdx.x*BN);
    const unsigned rows=(m+BM-1u)/BM,cols=(n+BN-1u)/BN;
    const unsigned long long budget=(12ull<<20)/((unsigned long long)BM*k*2u);
    const unsigned group=budget<1u?1u:(budget<rows?(unsigned)budget:rows);
    const unsigned long long band=(unsigned long long)group*cols;
    const unsigned long long flat=(unsigned long long)blockIdx.y*gridDim.x+blockIdx.x;
    const unsigned first=(unsigned)(flat/band)*group;
    const unsigned long long offset=flat%band;
    const unsigned height=group<rows-first?group:rows-first;
    return make_uint2((first+(unsigned)(offset%height))*BM,(unsigned)(offset/height)*BN);
}
template<int PLANES,int NT=2> struct source_fragment {
    uint32_t b[NT][PLANES][2];
};
template<bool REGISTER,int NT=2> struct tile16;

template<int NT> struct tile16<true,NT> {
    using geometry=qmm_frag::LaneTile<64,16,NT*32,1,4,3>;
    float acc[geometry::NT][4];
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for(int j=0;j<geometry::NT;++j)
            #pragma unroll
            for(int e=0;e<4;++e)acc[j][e]=0.f;
    }
    __device__ __forceinline__ static void load_activation(uint32_t (&a)[4],
        const __nv_bfloat16 *x,int stride,int kb) {
        const int lane=threadIdx.x&31;
        const int row=(lane&7)+((lane>>3)&1)*8;
        qmm_frag::ldmatrix4(a,x+row*stride+kb+(lane>>4)*8);
    }
    __device__ __forceinline__ static void load_activation_swizzled(uint32_t (&a)[4],
        const __nv_bfloat16 *x,int kb,int stride=64) {
        const int lane=threadIdx.x&31;
        const int row=(lane&7)+((lane>>3)&1)*8;
        qmm_frag::ldmatrix4(a,x+activation_at<true>(row,kb+(lane>>4)*8,stride));
    }
    template<int PLANES,bool CHECK_SOURCE=false,class Loader>
    __device__ __forceinline__ static source_fragment<PLANES,NT> decode_source(
        Loader load,int kb,unsigned *fallback=nullptr) {
        source_fragment<PLANES,NT> result={};
        static_assert(PLANES>=1&&PLANES<=3,"Operand/component count");
        static_assert(!CHECK_SOURCE||PLANES>1,"Exact native source decomposition");
        const int lane=threadIdx.x&31;
        // Each lane owns four original weights in the MMA B-fragment layout.
        // No dequantized weight plane is written to/read from shared memory.
        #pragma unroll
        for(int j=0;j<geometry::NT;++j) {

            bool exceptional=false;
            #pragma unroll
            for(int v=0;v<4;++v) {
                const float value=load(j*8+(lane>>2),kb+(lane&3)*2+(v&1)+(v>>1)*8);
                __nv_bfloat16 hi=__float2bfloat16_rn(value);
                bool finite=true;
                if constexpr(CHECK_SOURCE) {
                    const uint32_t bits=__float_as_uint(value);
                    finite=(bits&0x7f800000u)!=0x7f800000u;
                    if(finite&&(__bfloat16_as_ushort(hi)&0x7fffu)==0x7f80u)
                        hi=__ushort_as_bfloat16((unsigned short)((bits>>16u&0x8000u)|0x7f7fu));
                }
                const int pair=v>>1,shift=(v&1)*16;
                result.b[j][0][pair]|=(uint32_t)__bfloat16_as_ushort(hi)<<shift;
                if constexpr(PLANES>1) {
                    float residual=value-__bfloat162float(hi);
                    const __nv_bfloat16 lo=__float2bfloat16_rn(residual);
                    residual-=__bfloat162float(lo);
                    result.b[j][1][pair]|=(uint32_t)__bfloat16_as_ushort(lo)<<shift;
                    if constexpr(PLANES==3) {
                        const __nv_bfloat16 tail=__float2bfloat16_rn(residual);
                        result.b[j][2][pair]|=(uint32_t)__bfloat16_as_ushort(tail)<<shift;
                        residual-=__bfloat162float(tail);
                    }
                    if constexpr(CHECK_SOURCE)exceptional|=!finite||residual!=0.f;
                }
            }
            if constexpr(CHECK_SOURCE)if(exceptional)atomicOr(fallback,1u);
        }
        return result;
    }
    template<int PLANES>
    __device__ __forceinline__ void multiply_fragment(const uint32_t (&a)[4],
        const source_fragment<PLANES,NT> &source) {
        // The same decoded B fragment can serve all M tiles of this warp.
        #pragma unroll
        for(int j=0;j<geometry::NT;++j)
            #pragma unroll
            for(int plane=0;plane<PLANES;++plane)
                qmm_frag::mma(acc[j],a,source.b[j][plane][0],source.b[j][plane][1]);
    }
    template<int PLANES,bool CHECK_SOURCE=false,class Loader>
    __device__ __forceinline__ void multiply_source(const uint32_t (&a)[4],
        Loader load,int kb,unsigned *fallback=nullptr) {
        const auto source=decode_source<PLANES,CHECK_SOURCE>(load,kb,fallback);
        multiply_fragment(a,source);
    }
    __device__ __forceinline__ void multiply_with_activation(const uint32_t (&a)[4],
        const __nv_bfloat16 *weight,int stride,int kb) {
        const int lane=threadIdx.x&31;
        #pragma unroll
        for(int j=0;j<geometry::NT;++j) {
            uint32_t b[2];
            // B is physically [N,K], matching the column-major MMA operand.
            qmm_frag::ldmatrix2(b,weight+(j*8+(lane&7))*stride+kb+((lane>>3)&1)*8);
            qmm_frag::mma(acc[j],a,b[0],b[1]);
        }
    }
    __device__ __forceinline__ void multiply(const __nv_bfloat16 *x,
        const __nv_bfloat16 *weight,int stride,int kb) {
        uint32_t a[4];load_activation(a,x,stride,kb);
        multiply_with_activation(a,weight,stride,kb);
    }
    __device__ __forceinline__ void store(float *output,int stride=16) const {
        const int lane=threadIdx.x&31,row=lane>>2,col=(lane&3)*2;
        #pragma unroll
        for(int j=0;j<geometry::NT;++j) {
            output[row*stride+j*8+col]=acc[j][0];
            output[row*stride+j*8+col+1]=acc[j][1];
            output[(row+8)*stride+j*8+col]=acc[j][2];
            output[(row+8)*stride+j*8+col+1]=acc[j][3];
        }
    }
};

template<> struct tile16<false> {
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,float> acc;
    __device__ __forceinline__ void clear() {nvcuda::wmma::fill_fragment(acc,0.f);}
    __device__ __forceinline__ void multiply(const __nv_bfloat16 *x,
        const __nv_bfloat16 *weight,int stride,int kb) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,16,16,16,__nv_bfloat16,nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,16,16,16,__nv_bfloat16,nvcuda::wmma::col_major> b;
        nvcuda::wmma::load_matrix_sync(a,x+kb,stride);
        nvcuda::wmma::load_matrix_sync(b,weight+kb,stride);
        nvcuda::wmma::mma_sync(acc,a,b,acc);
    }
    __device__ __forceinline__ void store(float *output,int stride=16) const {
        nvcuda::wmma::store_matrix_sync(output,acc,stride,nvcuda::wmma::mem_row_major);
    }
};
template<bool REGISTER>
__device__ __forceinline__ void multiply_planes(tile16<REGISTER> &acc,
    const __nv_bfloat16 *x,const __nv_bfloat16 *high,
    const __nv_bfloat16 *low,const __nv_bfloat16 *tail,int stride,int kb) {
    // Keep the original K16/high/low/tail ordering for every output element.
    if constexpr(REGISTER) {
        uint32_t a[4];tile16<true>::load_activation(a,x,stride,kb);
        acc.multiply_with_activation(a,high,stride,kb);
        acc.multiply_with_activation(a,low,stride,kb);
        acc.multiply_with_activation(a,tail,stride,kb);
    } else {
        acc.multiply(x,high,stride,kb);
        acc.multiply(x,low,stride,kb);
        acc.multiply(x,tail,stride,kb);
    }
}
}
