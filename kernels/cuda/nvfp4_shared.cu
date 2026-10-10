// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold v0.6.1 qwen4_exp/cuda/nvfp4.py::_fp4mm,
// pin 17c73e189f5e6a5304cda7ea37f086f9c49b4788; see frozen LICENSE/NOTICE.
#include "lie/cuda_nvfp4_shared.h"
#include "qmm_frag.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {
constexpr int PATTERN_STAGES=3;
constexpr int REDUCE_TILE=1024,REDUCE_THREADS=128;

__global__ void tile_packed_codes(const uint8_t *src,uint8_t *dst,
                                  uint32_t experts,uint32_t n,uint32_t k) {
    const uint64_t at=(uint64_t)blockIdx.x*256+threadIdx.x;
    const uint64_t count=(uint64_t)experts*n*k/2;
    if(at>=count)return;
    uint32_t col=at%64;uint64_t t=at/64;
    uint32_t byte=t%32;t/=32;
    uint32_t kb=t%(k/64);t/=k/64;
    uint32_t nb=t%(n/64),e=t/(n/64);
    const uint64_t source=((uint64_t)e*n+nb*64+col)*(k/2)+kb*32+byte;
    dst[at]=src[source];
}

__global__ void transpose_packed_scales(const uint8_t *src,uint8_t *dst,
                                        uint32_t experts,uint32_t n,uint32_t k) {
    const uint64_t at=(uint64_t)blockIdx.x*256+threadIdx.x;
    const uint64_t count=(uint64_t)experts*n*(k/16);
    if(at>=count)return;
    const uint32_t row=at%n,block=(at/n)%(k/16),e=at/((uint64_t)n*(k/16));
    dst[at]=src[((uint64_t)e*n+row)*(k/16)+block];
}

__global__ void repeat_tensor_scale(const float *src,float *dst,
                                    uint32_t experts,uint32_t n,uint32_t count) {
    const uint64_t at=(uint64_t)blockIdx.x*256+threadIdx.x;
    const uint64_t total=(uint64_t)experts*n;
    if(at>=total)return;
    const uint32_t e=at/n;
    dst[at]=src[count==1?0:e];
}

__device__ __forceinline__ void copy16(void *to,const void *from,int bytes) {
    const uint32_t shared=static_cast<uint32_t>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::
        "r"(shared),"l"(from),"r"(bytes) : "memory");
}

template<int BM>
__device__ __forceinline__ void queue_pattern_tile(
        const uint16_t *x,const uint16_t *w,uint16_t *ax,uint16_t *bw,
        int M,int K,int x_stride,int m0,int n_tile,int b,int stage,int tid,int threads) {
    uint16_t *x_tile=ax+static_cast<size_t>(stage)*BM*16;
    uint16_t *w_tile=bw+static_cast<size_t>(stage)*16*64;
    for(int at=tid;at<BM*16/8;at+=threads) {
        const int row=m0+at/2,col=b*16+(at%2)*8;
        const uint16_t *source=row<M?x+static_cast<size_t>(row)*x_stride+col:x;
        copy16(x_tile+static_cast<size_t>(at)*8,source,row<M?16:0);
    }
    const uint16_t *source=w+
        ((static_cast<size_t>(n_tile)*(K/64)+b/4)*64+(b%4)*16)*64;
    for(int at=tid;at<16*64/8;at+=threads)
        copy16(w_tile+static_cast<size_t>(at)*8,source+static_cast<size_t>(at)*8,16);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void wait_pattern_tile(int queued) {
    if(queued>=3)asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    else if(queued==2)asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ uint16_t e2m1_pattern(uint8_t code) {
    const uint32_t m=code&7u;
    const uint32_t pat=m==0?0u:((126u+(m>>1))<<7)|((m>=2?m&1u:0u)<<6);
    return static_cast<uint16_t>(pat|((code&8u)<<12));
}
__device__ __forceinline__ float e4m3_value(uint8_t byte) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte),__NV_E4M3)));
}
__device__ __forceinline__ void ldmatrix2_trans(uint32_t (&r)[2],const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]),"=r"(r[1]):"r"(qmm_frag::smem(p)));
}

template <int BM,int WM,int WN,int GPI,bool PACKED,bool F32,bool PIPELINED>
__global__ void __launch_bounds__(WM*WN*32) fp4mm(
        const uint16_t *__restrict__ X,const void *__restrict__ W,
        const void *__restrict__ S,const float *__restrict__ S2,
        void *__restrict__ OUT,float *__restrict__ PART,
        int M,int N,int K,int x_stride,int SK) {
    static_assert(!PIPELINED || !PACKED,"Only pattern-BF16 weights use async staging");
    constexpr int THREADS=WM*WN*32,MT=BM/WM/16,NT=64/WN/8;
    extern __shared__ __align__(16) unsigned char tile_bytes[];
    uint16_t *ax=reinterpret_cast<uint16_t*>(tile_bytes);
    uint16_t *bw=ax+(PIPELINED?PATTERN_STAGES:1)*BM*16;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int wm=warp/WN,wn=warp%WN;
    const int m0=blockIdx.x*BM,n0=blockIdx.y*64,PER=(K/16)/SK;
    const int slice=blockIdx.z;
    float acc[MT][NT][4];
#pragma unroll
    for(int i=0;i<MT;++i)
#pragma unroll
        for(int j=0;j<NT;++j)
#pragma unroll
            for(int q=0;q<4;++q)acc[i][j][q]=0.0f;
    [[maybe_unused]] int next=0,queued=0;
    if constexpr(PIPELINED) {
        while(next<PER && queued<PATTERN_STAGES) {
            queue_pattern_tile<BM>(X,static_cast<const uint16_t*>(W),ax,bw,
                M,K,x_stride,m0,static_cast<int>(blockIdx.y),slice*PER+next,
                next%PATTERN_STAGES,tid,THREADS);
            ++next;++queued;
        }
    }
    for(int group=0;group<PER/GPI;++group) {
#pragma unroll
        for(int inner=0;inner<GPI;++inner) {
            const int b=slice*PER+group*GPI+inner;
            const uint16_t *x_tile,*w_tile;
            if constexpr(PIPELINED) {
                wait_pattern_tile(queued);
                __syncthreads();
                const int stage=(group*GPI+inner)%PATTERN_STAGES;
                x_tile=ax+static_cast<size_t>(stage)*BM*16;
                w_tile=bw+static_cast<size_t>(stage)*16*64;
            } else {
                for(int at=tid;at<BM*16;at+=THREADS) {
                    const int row=m0+at/16;
                    ax[at]=row<M?X[static_cast<size_t>(row)*x_stride+b*16+at%16]:0;
                }
                for(int at=tid;at<16*64;at+=THREADS) {
                    const int ki=at/64,col=at%64;
                    if constexpr(PACKED) {
                        const uint8_t *w=static_cast<const uint8_t*>(W);
                        const size_t off=(((static_cast<size_t>(blockIdx.y)*(K/64)+b/4)*32+
                            (b%4)*8+ki/2)*64+col);
                        const uint8_t code=(w[off]>>((ki&1)*4))&15u;
                        bw[at]=e2m1_pattern(code);
                    } else {
                        const uint16_t *w=static_cast<const uint16_t*>(W);
                        const size_t off=(((static_cast<size_t>(blockIdx.y)*(K/64)+b/4)*64+
                            (b%4)*16+ki)*64+col);
                        bw[at]=w[off];
                    }
                }
                __syncthreads();
                x_tile=ax;w_tile=bw;
            }
#pragma unroll
            for(int j=0;j<NT;++j) {
                const int col=n0+wn*(64/WN)+j*8+(lane&3)*2;
                float s0,s1;
                if constexpr(PACKED) {
                    const uint8_t *s=static_cast<const uint8_t*>(S);
                    s0=e4m3_value(s[static_cast<size_t>(b)*N+col])*S2[col];
                    s1=e4m3_value(s[static_cast<size_t>(b)*N+col+1])*S2[col+1];
                } else {
                    const float *s=static_cast<const float*>(S);
                    s0=s[static_cast<size_t>(b)*N+col];
                    s1=s[static_cast<size_t>(b)*N+col+1];
                }
                const int bcol=wn*(64/WN)+j*8;
                uint32_t bf[2];
                ldmatrix2_trans(bf,w_tile+(lane&15)*64+bcol);
#pragma unroll
                for(int i=0;i<MT;++i) {
                    const int row=wm*(BM/WM)+i*16+(lane&7)+((lane>>3)&1)*8;
                    const int ka=(lane>>4)*8;
                    uint32_t af[4];float p[4];
                    qmm_frag::ldmatrix4(af,x_tile+row*16+ka);
                    qmm_frag::mma0(p,af,bf[0],bf[1]);
                    acc[i][j][0]=__fmaf_rn(p[0],s0,acc[i][j][0]);
                    acc[i][j][1]=__fmaf_rn(p[1],s1,acc[i][j][1]);
                    acc[i][j][2]=__fmaf_rn(p[2],s0,acc[i][j][2]);
                    acc[i][j][3]=__fmaf_rn(p[3],s1,acc[i][j][3]);
                }
            }
            __syncthreads();
            if constexpr(PIPELINED) {
                --queued;
                if(next<PER) {
                    queue_pattern_tile<BM>(X,static_cast<const uint16_t*>(W),ax,bw,
                        M,K,x_stride,m0,static_cast<int>(blockIdx.y),slice*PER+next,
                        next%PATTERN_STAGES,tid,THREADS);
                    ++next;++queued;
                }
            }
        }
    }
#pragma unroll
    for(int i=0;i<MT;++i)
#pragma unroll
        for(int j=0;j<NT;++j) {
            const int col=n0+wn*(64/WN)+j*8+(lane&3)*2;
#pragma unroll
            for(int h=0;h<2;++h) {
                const int row=m0+wm*(BM/WM)+i*16+(lane>>2)+h*8;
                if(row>=M)continue;
                const size_t off=static_cast<size_t>(row)*N+col;
                const float v0=acc[i][j][2*h],v1=acc[i][j][2*h+1];
                if(SK>1) {
                    PART[static_cast<size_t>(slice)*M*N+off]=v0;
                    PART[static_cast<size_t>(slice)*M*N+off+1]=v1;
                } else if constexpr(F32) {
                    float *out=static_cast<float*>(OUT);out[off]=v0;out[off+1]=v1;
                } else {
                    __nv_bfloat16 *out=static_cast<__nv_bfloat16*>(OUT);
                    out[off]=__float2bfloat16_rn(v0);
                    out[off+1]=__float2bfloat16_rn(v1);
                }
            }
        }
}

template <bool F32>
__global__ void reduce(const float *__restrict__ part,void *__restrict__ output,
                       size_t cells,int SK) {
    // Pinned _reduce uses a 1024-cell tile with num_warps=4. Each lane
    // owns eight independent cells and visits K slices in source order.
    for(int lane=threadIdx.x;lane<REDUCE_TILE;lane+=REDUCE_THREADS) {
        const size_t at=static_cast<size_t>(blockIdx.x)*REDUCE_TILE+lane;
        if(at>=cells)continue;
        float v=part[at];
        for(int s=1;s<SK;++s)v=v+part[static_cast<size_t>(s)*cells+at];
        if constexpr(F32)static_cast<float*>(output)[at]=v;
        else static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(v);
    }
}

__global__ void shared_act(const __nv_bfloat16 *__restrict__ gu,
                           __nv_bfloat16 *__restrict__ out,size_t cells,int width) {
    const size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at>=cells)return;
    const size_t row=at/width,col=at%width;
    const float gate=__bfloat162float(gu[row*2*width+col]);
    const float up=__bfloat162float(gu[row*2*width+width+col]);
    const float silu=gate/(1.0f+expf(-gate));
    const float rounded=__bfloat162float(__float2bfloat16_rn(silu));
    out[at]=__float2bfloat16_rn(rounded*up);
}
template <typename T>
__global__ void slot_copy(const T *__restrict__ source,T *__restrict__ pairs,
                          size_t cells,int slots,int slot,int width) {
    const size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at>=cells)return;
    const size_t row=at/width,col=at%width;
    pairs[(row*slots+slot)*width+col]=source[at];
}
__global__ void slot_bf16_f32(const __nv_bfloat16 *__restrict__ source,
                              float *__restrict__ pairs,size_t cells,int slots,int slot,int width) {
    const size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at>=cells)return;
    const size_t row=at/width,col=at%width;
    pairs[(row*slots+slot)*width+col]=__bfloat162float(source[at]);
}

lie_status result(cudaError_t r,lie_error *e) {
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Shared FP4 CUDA matmul failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
template <int BM,int WM,int WN,int GPI,bool PACKED,bool F32,bool PIPELINED>
cudaError_t launch(const lie_cuda_nvfp4_shared_args *a,const lie_cuda_nvfp4_shared_sizes *z) {
    dim3 grid((a->m+BM-1)/BM,a->n/64,z->split_k);
    constexpr size_t shared=(PIPELINED?PATTERN_STAGES:1)*(BM*16+16*64)*sizeof(uint16_t);
    fp4mm<BM,WM,WN,GPI,PACKED,F32,PIPELINED><<<grid,WM*WN*32,shared,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const uint16_t*>(a->x.data),a->weight.data,a->scale.data,
        static_cast<const float*>(a->scale2.data),a->output.data,
        static_cast<float*>(a->partials.data),a->m,a->n,a->k,a->x_stride,z->split_k);
    return cudaGetLastError();
}
template <int BM,int WM,int WN,bool PACKED,bool F32,bool PIPELINED>
cudaError_t by_gpi(const lie_cuda_nvfp4_shared_args *a,const lie_cuda_nvfp4_shared_sizes *z) {
    if(z->gpi==4)return launch<BM,WM,WN,4,PACKED,F32,PIPELINED>(a,z);
    if(z->gpi==2)return launch<BM,WM,WN,2,PACKED,F32,PIPELINED>(a,z);
    return launch<BM,WM,WN,1,PACKED,F32,PIPELINED>(a,z);
}
template <bool PACKED,bool F32,bool PIPELINED>
cudaError_t by_bucket(const lie_cuda_nvfp4_shared_args *a,const lie_cuda_nvfp4_shared_sizes *z) {
    if(z->bucket==16)return by_gpi<16,1,4,PACKED,F32,PIPELINED>(a,z);
    if(z->bucket==32)return by_gpi<32,2,2,PACKED,F32,PIPELINED>(a,z);
    if(z->bucket==64)return by_gpi<64,2,2,PACKED,F32,PIPELINED>(a,z);
    return by_gpi<128,4,2,PACKED,F32,PIPELINED>(a,z);
}
} // namespace

extern "C" lie_status lie_cuda_nvfp4_shared_enqueue(const lie_cuda_nvfp4_shared_args *a,lie_error *e) {
    lie_cuda_nvfp4_shared_sizes z;
    lie_status s=lie_cuda_nvfp4_shared_validate(a,&z,e);if(s!=LIE_OK)return s;
    cudaError_t r;
    const bool pipeline=!a->packed && !(a->x_stride%8) &&
        !((uintptr_t)a->x.data%16) && !((uintptr_t)a->weight.data%16);
    if(a->packed)r=a->f32?by_bucket<true,true,false>(a,&z):by_bucket<true,false,false>(a,&z);
    else if(pipeline)r=a->f32?by_bucket<false,true,true>(a,&z):by_bucket<false,false,true>(a,&z);
    else r=a->f32?by_bucket<false,true,false>(a,&z):by_bucket<false,false,false>(a,&z);
    if(r!=cudaSuccess)return result(r,e);
    if(z.split_k>1) {
        const uint64_t cells=static_cast<uint64_t>(a->m)*a->n;
        const uint32_t blocks=static_cast<uint32_t>((cells+REDUCE_TILE-1)/REDUCE_TILE);
        if(a->f32)reduce<true><<<blocks,REDUCE_THREADS,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const float*>(a->partials.data),a->output.data,cells,z.split_k);
        else reduce<false><<<blocks,REDUCE_THREADS,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const float*>(a->partials.data),a->output.data,cells,z.split_k);
        return result(cudaGetLastError(),e);
    }
    return LIE_OK;
}
extern "C" lie_status lie_cuda_nvfp4_shared_pack_enqueue(
        const lie_cuda_nvfp4_shared_pack_args *a,lie_error *e) {
    lie_cuda_nvfp4_shared_pack_sizes z;
    lie_status s=lie_cuda_nvfp4_shared_pack_validate(a,&z,e);if(s!=LIE_OK)return s;
    const uint64_t codes=z.codes,scales=z.scales,rows=z.row_scale2;
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    tile_packed_codes<<<static_cast<uint32_t>((codes+255)/256),256,0,stream>>>(
        static_cast<const uint8_t*>(a->codes.data),static_cast<uint8_t*>(a->tiled_codes.data),
        a->experts,a->rows,a->columns);
    lie_status r=result(cudaGetLastError(),e);if(r!=LIE_OK)return r;
    transpose_packed_scales<<<static_cast<uint32_t>((scales+255)/256),256,0,stream>>>(
        static_cast<const uint8_t*>(a->scales.data),static_cast<uint8_t*>(a->tiled_scales.data),
        a->experts,a->rows,a->columns);
    r=result(cudaGetLastError(),e);if(r!=LIE_OK)return r;
    repeat_tensor_scale<<<static_cast<uint32_t>((rows/4+255)/256),256,0,stream>>>(
        static_cast<const float*>(a->scale2.data),static_cast<float*>(a->row_scale2.data),
        a->experts,a->rows,a->scale2_count);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_nvfp4_shared_act_enqueue(const lie_cuda_nvfp4_shared_act_args *a,
                                                           lie_error *e) {
    lie_status s=lie_cuda_nvfp4_shared_act_validate(a,e);if(s!=LIE_OK)return s;
    const uint64_t cells=static_cast<uint64_t>(a->rows)*a->width;
    shared_act<<<static_cast<uint32_t>((cells+255)/256),256,0,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16*>(a->gate_up.data),
        static_cast<__nv_bfloat16*>(a->activation.data),cells,a->width);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_nvfp4_slot_copy_enqueue(const lie_cuda_nvfp4_slot_copy_args *a,
                                                         lie_error *e) {
    lie_status s=lie_cuda_nvfp4_slot_copy_validate(a,e);if(s!=LIE_OK)return s;
    const uint64_t cells=static_cast<uint64_t>(a->rows)*a->width;
    const uint32_t blocks=static_cast<uint32_t>((cells+255)/256);
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    if(a->scalar_bytes==2)
        slot_copy<<<blocks,256,0,stream>>>(static_cast<const uint16_t*>(a->source.data),
            static_cast<uint16_t*>(a->pairs.data),cells,a->slots,a->slot,a->width);
    else
        slot_copy<<<blocks,256,0,stream>>>(static_cast<const uint32_t*>(a->source.data),
            static_cast<uint32_t*>(a->pairs.data),cells,a->slots,a->slot,a->width);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_nvfp4_slot_bf16_f32_enqueue(const lie_cuda_nvfp4_slot_bf16_f32_args *a,
                                                              lie_error *e) {
    lie_status s=lie_cuda_nvfp4_slot_bf16_f32_validate(a,e);if(s!=LIE_OK)return s;
    const uint64_t cells=static_cast<uint64_t>(a->rows)*a->width;
    slot_bf16_f32<<<static_cast<uint32_t>((cells+255)/256),256,0,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16*>(a->source.data),
        static_cast<float*>(a->pairs.data),cells,a->slots,a->slot,a->width);
    return result(cudaGetLastError(),e);
}
