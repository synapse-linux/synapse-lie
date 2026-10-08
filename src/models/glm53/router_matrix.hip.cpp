/* SPDX-License-Identifier: MIT */
/* Original F32 router, selected matrix experiment. Kyojin's wide hgemm
 * dispatch motivated tiling; LIE owns the arithmetic and original weights.
 * Nine BF16 terms approximate each F32/F32 product, with compensated F32
 * partial sums. BF16 underflow and changed association require qualification. */
#include <hip/hip_runtime.h>
#include <cstdint>
namespace glm53_router_matrix {
using v16s=short __attribute__((ext_vector_type(16)));
using v8f=float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ uint16_t truncate(float x) {
    return static_cast<uint16_t>(__float_as_uint(x)>>16);
}
__device__ __forceinline__ float expand(uint16_t x) {
    return __uint_as_float(uint32_t(x)<<16);
}
template<int BM,int BN,int WM,int WN>
__launch_bounds__(WM*WN*32) __global__ void project(
    float *__restrict__ out,const float *__restrict__ w,
    const float *__restrict__ x,unsigned k,unsigned m,unsigned n) {
    constexpr int NT=WM*WN*32,AR=BM/(WM*16),BT=BN/(WN*16);
    static_assert(BM%(WM*16)==0 && BN%(WN*16)==0);
    constexpr int AP=(BM*8+NT-1)/NT,BP=(BN*8+NT-1)/NT;
    __shared__ uint2 wa[3][BM][8];
    __shared__ uint2 xb[3][BN][8];
    unsigned tid=threadIdx.x,lane=tid&31,sub=lane&15,half=lane>>4;
    unsigned wave=tid>>5,wr=wave/WN,wt=wave%WN;
    unsigned rb=blockIdx.y*BM,tb=blockIdx.x*BN;
    float4 aw[AP],bx[BP];
    v8f acc[4][AR][BT]{},sum[AR][BT]{},correction[AR][BT]{};
    const auto fetch=[&](unsigned kb) {
#pragma unroll
        for(int j=0;j<AP;++j) {
            unsigned u=tid+j*NT,r=rb+u/8,c=(u%8)*4;
            aw[j]=u<BM*8 && r<m ? *reinterpret_cast<const float4 *>(w+size_t(r)*k+kb+c):make_float4(0,0,0,0);
        }
#pragma unroll
        for(int j=0;j<BP;++j) {
            unsigned u=tid+j*NT,t=tb+u/8,c=(u%8)*4;
            bx[j]=u<BN*8 && t<n ? *reinterpret_cast<const float4 *>(x+size_t(t)*k+kb+c):make_float4(0,0,0,0);
        }
    };
    const auto deposit=[&](float4 v,uint2 *target,unsigned plane_stride) {
        float f[4]={v.x,v.y,v.z,v.w};
#pragma unroll
        for(int part=0;part<3;++part) {
            uint16_t h[4];
#pragma unroll
            for(int z=0;z<4;++z) {h[z]=truncate(f[z]);f[z]-=expand(h[z]);}
            target[part*plane_stride]=make_uint2(uint32_t(h[0])|(uint32_t(h[1])<<16),
                uint32_t(h[2])|(uint32_t(h[3])<<16));
        }
    };
    const auto commit=[&]() {
#pragma unroll
        for(int j=0;j<AP;++j) {
            unsigned u=tid+j*NT,r=u/8,c=(u%8)^((r>>1)&7);
            if(u<BM*8)deposit(aw[j],&wa[0][r][c],BM*8);
        }
#pragma unroll
        for(int j=0;j<BP;++j) {
            unsigned u=tid+j*NT,t=u/8,c=(u%8)^((t>>1)&7);
            if(u<BN*8)deposit(bx[j],&xb[0][t][c],BN*8);
        }
    };
    fetch(0);
    for(unsigned kb=0;kb<k;kb+=32) {
        commit();__syncthreads();
        if(kb+32<k)fetch(kb+32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int kh=0;kh<2;++kh) {
            v16s a[3][AR];
#pragma unroll
            for(int i=0;i<AR;++i) {
                unsigned r=(wr*AR+i)*16+sub;
#pragma unroll
                for(int part=0;part<3;++part) {
                    uint2 c[4];
#pragma unroll
                    for(int z=0;z<4;++z)c[z]=wa[part][r][(kh*4+z)^((r>>1)&7)];
                    __builtin_memcpy(&a[part][i],c,32);
                }
            }
#pragma unroll
            for(int j=0;j<BT;++j) {
                unsigned t=(wt*BT+j)*16+sub;
                v16s b[3];
#pragma unroll
                for(int part=0;part<3;++part) {
                    uint2 c[4];
#pragma unroll
                    for(int z=0;z<4;++z)c[z]=xb[part][t][(kh*4+z)^((t>>1)&7)];
                    __builtin_memcpy(&b[part],c,32);
                }
#pragma unroll
                for(int i=0;i<AR;++i) {
                    acc[0][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[0][i],b[0],acc[0][i][j]);
                    acc[1][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[0][i],b[1],acc[1][i][j]);
                    acc[1][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[1][i],b[0],acc[1][i][j]);
                    acc[2][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[0][i],b[2],acc[2][i][j]);
                    acc[2][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[1][i],b[1],acc[2][i][j]);
                    acc[2][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[2][i],b[0],acc[2][i][j]);
                    acc[3][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[1][i],b[2],acc[3][i][j]);
                    acc[3][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[2][i],b[1],acc[3][i][j]);
                    acc[3][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[2][i],b[2],acc[3][i][j]);
                }
            }
        }
        if((kb&127)==96 || kb+32==k) {
#pragma unroll
            for(int i=0;i<AR;++i) {
#pragma unroll
                for(int j=0;j<BT;++j) {
                    v8f v=(((acc[0][i][j]+acc[1][i][j])+acc[2][i][j])+acc[3][i][j])-correction[i][j];
                    v8f next=sum[i][j]+v;
                    correction[i][j]=(next-sum[i][j])-v;sum[i][j]=next;
#pragma unroll
                    for(int part=0;part<4;++part)acc[part][i][j]=v8f{};
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<AR;++i)for(int j=0;j<BT;++j) {
        unsigned t=tb+(wt*BT+j)*16+sub;
#pragma unroll
        for(int z=0;z<8;++z) {
            unsigned r=rb+(wr*AR+i)*16+2*z+half;
            if(t<n && r<m)out[size_t(t)*m+r]=sum[i][j][z];
        }
    }
}
}
extern "C" int lie_glm53_router_matrix_launch(void *opaque,float *out,const void *w,
    const float *x,unsigned k,unsigned m,unsigned n) {
    if(!opaque || !out || !w || !x || k!=4096 || m!=288 || !n || n>2048)
        return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL((glm53_router_matrix::project<32,64,1,4>),
        dim3((n+63)/64,(m+31)/32),dim3(128),0,stream,out,
        static_cast<const float *>(w),x,k,m,n);
    return int(hipGetLastError());
}
