/* SPDX-License-Identifier: MIT */
/* Owned BF16-weight/F32-input matrix experiment. Kyojin's wide hgemm policy
 * motivated replacing four-token dot products; its F16-only data contract is
 * not substituted. Qwen's tiled LDS/WMMA scheduling informs this implementation.
 * Three BF16 terms retain the input mantissa for ordinary normalized values.
 * Very small residuals can underflow; WMMA changes F32 accumulation order.
 * This is an opt-in numerical candidate, not a bit-exact projection. */
#include <hip/hip_runtime.h>
#include <cstdint>
namespace glm53_bf16_matrix {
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
    float *__restrict__ out,const uint16_t *__restrict__ w,
    const float *__restrict__ x,unsigned k,unsigned m,unsigned n) {
    constexpr int NT=WM*WN*32,AR=BM/(WM*16),BT=BN/(WN*16);
    static_assert(BM%(WM*16)==0 && BN%(WN*16)==0);
    constexpr int AP=(BM*4+NT-1)/NT,BP=(BN*8+NT-1)/NT;
    __shared__ uint4 wa[BM][4];
    __shared__ uint2 xb[3][BN][8];
    unsigned tid=threadIdx.x,lane=tid&31,sub=lane&15,half=lane>>4;
    unsigned wave=tid>>5,wr=wave/WN,wt=wave%WN;
    unsigned rb=blockIdx.y*BM,tb=blockIdx.x*BN;
    uint4 aw[AP];float4 bx[BP];
    v8f acc[3][AR][BT]{};
    v8f sum[AR][BT]{},correction[AR][BT]{};
    const auto fetch=[&](unsigned kb) {
#pragma unroll
        for(int j=0;j<AP;++j) {
            unsigned u=tid+j*NT,r=rb+u/4,c=(u%4)*8;
            aw[j]=u<BM*4 && r<m ? *reinterpret_cast<const uint4 *>(w+size_t(r)*k+kb+c):make_uint4(0,0,0,0);
        }
#pragma unroll
        for(int j=0;j<BP;++j) {
            unsigned u=tid+j*NT,t=tb+u/8,c=(u%8)*4;
            bx[j]=u<BN*8 && t<n ? *reinterpret_cast<const float4 *>(x+size_t(t)*k+kb+c):make_float4(0,0,0,0);
        }
    };
    const auto commit=[&]() {
#pragma unroll
        for(int j=0;j<AP;++j) {
            unsigned u=tid+j*NT,r=u/4,c=u%4;
            if(u<BM*4)wa[r][c^((r>>1)&3)]=aw[j];
        }
#pragma unroll
        for(int j=0;j<BP;++j) {
            unsigned u=tid+j*NT,t=u/8,c=u%8;
            if(u<BN*8) {
                float f[4]={bx[j].x,bx[j].y,bx[j].z,bx[j].w};
#pragma unroll
                for(int part=0;part<3;++part) {
                    uint16_t h[4];
#pragma unroll
                    for(int z=0;z<4;++z) { h[z]=truncate(f[z]);f[z]-=expand(h[z]); }
                    xb[part][t][c^((t>>1)&7)]=make_uint2(uint32_t(h[0])|(uint32_t(h[1])<<16),
                        uint32_t(h[2])|(uint32_t(h[3])<<16));
                }
            }
        }
    };
    fetch(0);
    for(unsigned kb=0;kb<k;kb+=32) {
        commit();__syncthreads();
        if(kb+32<k)fetch(kb+32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int kh=0;kh<2;++kh) {
            v16s a[AR];
#pragma unroll
            for(int i=0;i<AR;++i) {
                unsigned r=(wr*AR+i)*16+sub;
                uint4 c[2]={wa[r][(kh*2)^((r>>1)&3)],wa[r][(kh*2+1)^((r>>1)&3)]};
                __builtin_memcpy(&a[i],c,32);
            }
#pragma unroll
            for(int j=0;j<BT;++j) {
                unsigned t=(wt*BT+j)*16+sub;
#pragma unroll
                for(int part=0;part<3;++part) {
                    uint2 c[4];v16s b;
#pragma unroll
                    for(int z=0;z<4;++z)c[z]=xb[part][t][(kh*4+z)^((t>>1)&7)];
                    __builtin_memcpy(&b,c,32);
#pragma unroll
                    for(int i=0;i<AR;++i)
                        acc[part][i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i],b,acc[part][i][j]);
                }
            }
        }
        /* WMMA's long F32 chain has measurable bias on the K16384 gate.
         * Fold each 128-column partial with ordinary compensated F32 adds.
         * Keep all three activation terms; no relaxed comparison tolerance. */
        if((kb&127)==96 || kb+32==k) {
#pragma unroll
            for(int i=0;i<AR;++i) {
#pragma unroll
                for(int j=0;j<BT;++j) {
                    v8f v=((acc[0][i][j]+acc[1][i][j])+acc[2][i][j])-correction[i][j];
                    v8f next=sum[i][j]+v;
                    correction[i][j]=(next-sum[i][j])-v;sum[i][j]=next;
#pragma unroll
                    for(int part=0;part<3;++part)acc[part][i][j]=v8f{};
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<AR;++i) {
#pragma unroll
        for(int j=0;j<BT;++j) {
            unsigned t=tb+(wt*BT+j)*16+sub;
#pragma unroll
            for(int z=0;z<8;++z) {
                unsigned r=rb+(wr*AR+i)*16+2*z+half;
                if(t<n && r<m)out[size_t(t)*m+r]=sum[i][j][z];
            }
        }
    }
}
}
extern "C" int lie_glm53_bf16_matrix_launch(void *opaque,float *out,const void *w,
    const float *x,unsigned k,unsigned m,unsigned n) {
    if(!opaque || !out || !w || !x || !k || k>16384 || k%32 || !m || m>4096 || !n || n>2048)
        return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    if(m<=32)
        hipLaunchKernelGGL((glm53_bf16_matrix::project<32,32,1,2>),
            dim3((n+31)/32,(m+31)/32),dim3(64),0,stream,out,static_cast<const uint16_t *>(w),x,k,m,n);
    else
        hipLaunchKernelGGL((glm53_bf16_matrix::project<64,64,2,4>),
            dim3((n+63)/64,(m+63)/64),dim3(256),0,stream,out,static_cast<const uint16_t *>(w),x,k,m,n);
    return int(hipGetLastError());
}
