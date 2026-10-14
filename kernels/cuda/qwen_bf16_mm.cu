// SPDX-License-Identifier: MIT
// TensorFold v0.6.1 (17c73e189f5e6a5304cda7ea37f086f9c49b4788)
// qwen4_exp/cuda/bf16.py::_b16mm/_reduce operation port.
// Copyright (c) 2026 TensorFold contributors; see third_party/tensorfold-v061-path/LICENSE.
// C ABI, resource validation and CUDA launch ownership belong to LIE.
#include "lie/cuda_qwen_bf16_mm.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdint>

namespace {
namespace wmma=nvcuda::wmma;
constexpr int BK=64,BN=64,WARPS=4,THREADS=WARPS*32;
constexpr int STAGES=3;

__device__ __forceinline__ void async_copy_16(void *destination,const void *source,int valid_bytes) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
        "r"(shared),"l"(source),"r"(valid_bytes) : "memory");
}

template<int BM>
__device__ __forceinline__ void queue_tile(
    const __nv_bfloat16 *x,const __nv_bfloat16 *weights,
    __nv_bfloat16 *sx,__nv_bfloat16 *sw,
    int m,int n,int k,int x_stride,int tid,int k0,int stage) {
    __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*BK;
    __nv_bfloat16 *w_tile=sw+(size_t)stage*BN*BK;
    for(int at=tid;at<BM*BK/8;at+=THREADS) {
        const int row=(int)blockIdx.x*BM+at/(BK/8),col=k0+(at%(BK/8))*8;
        const __nv_bfloat16 *source=row<m?x+(size_t)row*x_stride+col:x;
        async_copy_16(x_tile+(size_t)at*8,source,row<m?16:0);
    }
    for(int at=tid;at<BN*BK/8;at+=THREADS) {
        const int row=(int)blockIdx.y*BN+at/(BK/8),col=k0+(at%(BK/8))*8;
        const __nv_bfloat16 *source=row<n?weights+(size_t)row*k+col:weights;
        async_copy_16(w_tile+(size_t)at*8,source,row<n?16:0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_tile(int queued) {
    if(queued>=3)asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if(queued==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<int BM,bool SPLIT,bool F32,bool PIPELINED>
__global__ void b16mm(const __nv_bfloat16 *__restrict__ x,const __nv_bfloat16 *__restrict__ weights,
                      void *__restrict__ output,float *__restrict__ partials,
                      int m,int n,int k,int x_stride,int sk) {
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int m0=(int)blockIdx.x*BM,n0=(int)blockIdx.y*BN,s=(int)blockIdx.z;
    const int blocks_per_slice=k/(sk*BK);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=(__nv_bfloat16*)shared_bytes;
    __nv_bfloat16 *sw=sx+(PIPELINED?STAGES:1)*BM*BK;
    __shared__ float staged[WARPS*16*16];
    constexpr int N_TILES=BN/16,TILES_PER_WARP=(BM/16)*N_TILES/WARPS;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[TILES_PER_WARP];
    for(int t=0;t<TILES_PER_WARP;++t)wmma::fill_fragment(acc[t],0.f);
    [[maybe_unused]] const __nv_bfloat16 zero=__float2bfloat16_rn(0.f);
    [[maybe_unused]] int next=0,queued=0;
    if constexpr(PIPELINED) {
        while(next<blocks_per_slice && queued<STAGES) {
            queue_tile<BM>(x,weights,sx,sw,m,n,k,x_stride,tid,
                (s*blocks_per_slice+next)*BK,next%STAGES);
            ++next;++queued;
        }
    }
    for(int block=0;block<blocks_per_slice;++block) {
        const __nv_bfloat16 *x_tile,*w_tile;
        if constexpr(PIPELINED) {
            wait_tile(queued);
            __syncthreads();
            x_tile=sx+(size_t)(block%STAGES)*BM*BK;
            w_tile=sw+(size_t)(block%STAGES)*BN*BK;
        } else {
            const int k0=(s*blocks_per_slice+block)*BK;
            for(int at=tid;at<BM*BK;at+=THREADS) {
                const int row=m0+at/BK,col=k0+at%BK;
                sx[at]=row<m?x[(size_t)row*x_stride+col]:zero;
            }
            for(int at=tid;at<BN*BK;at+=THREADS) {
                const int row=n0+at/BK,col=k0+at%BK;
                sw[at]=row<n?weights[(size_t)row*k+col]:zero;
            }
            __syncthreads();
            x_tile=sx;w_tile=sw;
        }
        // One ordered tensor-core dot per K16, four such dots per original BK64.
        for(int kb=0;kb<BK;kb+=16) {
            for(int t=0;t<TILES_PER_WARP;++t) {
                const int tile=warp+WARPS*t,mi=tile/N_TILES,ni=tile%N_TILES;
                wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b;
                wmma::load_matrix_sync(a,x_tile+mi*16*BK+kb,BK);
                // W[N,K] is the column-major view of W.T[K,N].
                wmma::load_matrix_sync(b,w_tile+ni*16*BK+kb,BK);
                wmma::mma_sync(acc[t],a,b,acc[t]);
            }
        }
        __syncthreads();
        if constexpr(PIPELINED) {
            --queued;
            if(next<blocks_per_slice) {
                queue_tile<BM>(x,weights,sx,sw,m,n,k,x_stride,tid,
                    (s*blocks_per_slice+next)*BK,next%STAGES);
                ++next;++queued;
            }
        }
    }
    for(int t=0;t<TILES_PER_WARP;++t) {
        const int tile=warp+WARPS*t,mi=tile/N_TILES,ni=tile%N_TILES;
        float *slot=staged+warp*16*16;
        wmma::store_matrix_sync(slot,acc[t],16,wmma::mem_row_major);
        __syncwarp();
        for(int at=lane;at<16*16;at+=32) {
            const int row=m0+mi*16+at/16,col=n0+ni*16+at%16;
            if(row<m && col<n) {
                const float value=slot[at];
                const size_t index=(size_t)row*n+col;
                if constexpr(SPLIT)partials[((size_t)s*m*n)+index]=value;
                else if constexpr(F32)((float*)output)[index]=value;
                else ((__nv_bfloat16*)output)[index]=__float2bfloat16_rn(value);
            }
        }
        __syncwarp();
    }
}

template<bool F32>
__global__ void reduce(const float *__restrict__ partials,void *__restrict__ output,size_t total,int sk) {
    // Original _reduce grid has one 1024-element tile and four warps per CTA.
    for(int lane=threadIdx.x;lane<1024;lane+=THREADS) {
        const size_t at=(size_t)blockIdx.x*1024+lane;
        if(at>=total)continue;
        float value=partials[at];
        for(int slice=1;slice<sk;++slice)value=value+partials[(size_t)slice*total+at];
        if constexpr(F32)((float*)output)[at]=value;
        else ((__nv_bfloat16*)output)[at]=__float2bfloat16_rn(value);
    }
}

static lie_status cuda_result(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Qwen BF16 matmul enqueue failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
template<int BM,bool SPLIT,bool F32,bool PIPELINED>
static lie_status launch(const lie_cuda_qwen_bf16_mm_args *a,const lie_cuda_qwen_bf16_mm_sizes *size,lie_error *e) {
    const dim3 grid(size->grid_m,size->grid_n,size->split_k);
    const size_t shared=(size_t)(PIPELINED?STAGES:1)*(BM+BN)*BK*sizeof(__nv_bfloat16);
    if(shared>48*1024) {
        /* TP1 owns one CUDA device per thread. The opt-in attribute is a
         * function property, so avoid repeating the host call per matmul. */
        static thread_local bool configured=false;
        if(!configured) {
            cudaError_t code=cudaFuncSetAttribute(b16mm<BM,SPLIT,F32,PIPELINED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared);
            if(code!=cudaSuccess) {
                if constexpr(PIPELINED)return launch<BM,SPLIT,F32,false>(a,size,e);
                return cuda_result(code,e);
            }
            configured=true;
        }
    }
    b16mm<BM,SPLIT,F32,PIPELINED><<<grid,THREADS,shared,(cudaStream_t)a->stream>>>(
        (const __nv_bfloat16*)a->x.data,(const __nv_bfloat16*)a->weights.data,
        a->output.data,(float*)a->partials.data,(int)a->m,(int)a->n,(int)a->k,(int)a->input_stride,(int)size->split_k);
    return cuda_result(cudaGetLastError(),e);
}
}

extern "C" lie_status lie_cuda_qwen_bf16_mm_enqueue(const lie_cuda_qwen_bf16_mm_args *a,lie_error *e) {
    lie_cuda_qwen_bf16_mm_sizes size;lie_status status=lie_cuda_qwen_bf16_mm_validate(a,&size,e);
    if(status!=LIE_OK)return status;
    const bool large=size.block_m==128,split=size.split_k>1,f32=a->output_f32!=0;
    /* The original Triton launch uses num_stages=3. Its common contiguous
     * ModelOpt rows can keep three K64 copies queued while WMMA consumes the
     * oldest tile. Nonaligned row strides retain the scalar staging path. */
    const bool pipeline=!(a->input_stride%8) &&
        !((uintptr_t)a->x.data%16) && !((uintptr_t)a->weights.data%16);
    if(large) {
        if(split)status=pipeline?launch<128,true,true,true>(a,&size,e):
            launch<128,true,true,false>(a,&size,e);
        else status=f32?(pipeline?launch<128,false,true,true>(a,&size,e):
            launch<128,false,true,false>(a,&size,e)):
            (pipeline?launch<128,false,false,true>(a,&size,e):
            launch<128,false,false,false>(a,&size,e));
    } else {
        if(split)status=pipeline?launch<16,true,true,true>(a,&size,e):
            launch<16,true,true,false>(a,&size,e);
        else status=f32?(pipeline?launch<16,false,true,true>(a,&size,e):
            launch<16,false,true,false>(a,&size,e)):
            (pipeline?launch<16,false,false,true>(a,&size,e):
            launch<16,false,false,false>(a,&size,e));
    }
    if(status!=LIE_OK || !split)return status;
    const size_t total=(size_t)a->m*a->n;
    if(f32)reduce<true><<<(total+1023)/1024,THREADS,0,(cudaStream_t)a->stream>>>(
        (const float*)a->partials.data,a->output.data,total,(int)size.split_k);
    else reduce<false><<<(total+1023)/1024,THREADS,0,(cudaStream_t)a->stream>>>(
        (const float*)a->partials.data,a->output.data,total,(int)size.split_k);
    return cuda_result(cudaGetLastError(),e);
}
