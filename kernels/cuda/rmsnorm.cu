// SPDX-License-Identifier: MIT AND Apache-2.0
// TensorFold v0.6.1 glue.py _rmsnorm/_add_streams, frozen pin
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain
// third_party/tensorfold-v061-path/{LICENSE,NOTICE} and initial MIT notices.
// Copyright (c) 2026 TensorFold contributors.
// CUDA translation, C17 loan validation and fault ownership: Synapse.
// The actual original2560/10240 TTGIR/PTX/SASS captured under local evidence/
// collective-mtp-primitives-dev-r1 supplies adjacent8/warp/cross-warp reduction
// and fused reciprocal+epsilon/sqrt.approx/div.full boundaries. GPU acceptance
// of this translation remains required; HOST contracts prove no arithmetic.
// Current selected SM121 source also restores complete packed producers,
// paired F32 normalization and the original add.bf16x2 stream addition.
// docs/CUDA-HC-RMS-PRODUCERS-SOURCE.md records this uncompiled increment.
#include "lie/cuda_rmsnorm.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__device__ __forceinline__ unsigned normalize_pair(float x0,float x1,float w0,float w1,float inv) {
    unsigned v;
    asm("{.reg .b64 x,w,s; .reg .b32 lo,hi; mov.b64 x,{%1,%2};\n"
        "mov.b64 w,{%3,%4}; mov.b64 s,{%5,%5}; mul.f32x2 x,x,s;\n"
        "mul.f32x2 x,x,w; mov.b64 {lo,hi},x; cvt.rn.bf16x2.f32 %0,hi,lo;}"
        :"=r"(v):"f"(x0),"f"(x1),"f"(w0),"f"(w1),"f"(inv));return v;
}
__device__ __forceinline__ unsigned add_pair(unsigned a,unsigned b) {
    unsigned v;asm("add.bf16x2 %0,%1,%2;":"=r"(v):"r"(a),"r"(b));return v;
}
template<unsigned BLOCK,unsigned WARPS,unsigned G=0>
__global__ void norm(lie_cuda_rmsnorm_args a,unsigned group_count,float reciprocal) {
    if(a.upstream_status.data && *(const unsigned*)a.upstream_status.data) {
        if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_UPSTREAM);
        return;
    }
    constexpr unsigned THREADS=WARPS*32,COUNT=BLOCK/THREADS;
    const unsigned group=G?G:group_count;
    unsigned t=threadIdx.x,lane=t&31,row=blockIdx.x,part=blockIdx.y;
    float x[COUNT],y[COUNT];bool invalid=false;
#pragma unroll
    for(unsigned chunk=0;chunk<COUNT/8;++chunk) {
        unsigned i=t*8+chunk*THREADS*8;uint4 input=make_uint4(0,0,0,0);
        // group is divisible by32: the mask admits a complete eight-channel
        // producer or none, including odd input strides/two-byte loans.
        if(i<group)input=lie_bf16_vector::load8((const __nv_bfloat16*)a.input.data+(size_t)row*a.input_stride+part*group+i);
#pragma unroll
        for(unsigned j=0;j<8;++j) {x[chunk*8+j]=lie_bf16_vector::component(input,j);invalid|=!isfinite(x[chunk*8+j]);}
    }
    if(__syncthreads_or(invalid)) {if(!t)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_NUMERIC);return;}
    // Original local reduction starts x1^2, then x0^2+x1^2, then x2.. in
    // register order. Fused square-adds are explicit, independent of nvcc flags.
    float total=__fmul_rn(x[1],x[1]);total=__fmaf_rn(x[0],x[0],total);
#pragma unroll
    for(unsigned j=2;j<COUNT;++j)total=__fmaf_rn(x[j],x[j],total);
    for(unsigned offset=16;offset;offset/=2)total=__fadd_rn(total,__shfl_xor_sync(0xffffffffu,total,offset));
    __shared__ float scratch[WARPS];
    if(!lane)scratch[t/32]=total;
    __syncthreads();
    if(t<32) {
        total=lane<WARPS?scratch[lane]:0.f;
        for(unsigned offset=WARPS/2;offset;offset/=2)total=__fadd_rn(total,__shfl_xor_sync(0xffffffffu,total,offset));
        if(!lane)scratch[0]=total;
    }
    __syncthreads();
    float inv=lie_hc_reduction::inverse_rms(scratch[0],reciprocal,a.epsilon);
    invalid=!isfinite(inv);
    float weights[COUNT];uint4 packed[COUNT/8];
#pragma unroll
    for(unsigned chunk=0;chunk<COUNT/8;++chunk) {
        unsigned i=t*8+chunk*THREADS*8;float4 w0=make_float4(0,0,0,0),w1=w0;
        if(i<group) {
            const float *w=(const float*)a.scale.data+part*group+i;
            w0=lie_bf16_vector::load_float4(w);w1=lie_bf16_vector::load_float4(w+4);
        }
#pragma unroll
        for(unsigned j=0;j<8;++j) {
            weights[chunk*8+j]=lie_bf16_vector::component(j<4?w0:w1,j&3u);
            invalid|=!isfinite(weights[chunk*8+j]);
        }
    }
#pragma unroll
    for(unsigned chunk=0;chunk<COUNT/8;++chunk) {
        unsigned j=chunk*8;
        packed[chunk]=make_uint4(normalize_pair(x[j],x[j+1],weights[j],weights[j+1],inv),
            normalize_pair(x[j+2],x[j+3],weights[j+2],weights[j+3],inv),
            normalize_pair(x[j+4],x[j+5],weights[j+4],weights[j+5],inv),
            normalize_pair(x[j+6],x[j+7],weights[j+6],weights[j+7],inv));
#pragma unroll
        for(unsigned k=0;k<8;++k) {y[j+k]=lie_bf16_vector::component(packed[chunk],k);invalid|=!isfinite(y[j+k]);}
    }
    if(__syncthreads_or(invalid)) {if(!t)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_NUMERIC);return;}
#pragma unroll
    for(unsigned chunk=0;chunk<COUNT/8;++chunk) {
        unsigned at=t*8+chunk*THREADS*8;
        float sum=__fadd_rn(y[chunk*8],y[chunk*8+1]);
#pragma unroll
        for(unsigned j=2;j<8;++j)sum=__fadd_rn(sum,y[chunk*8+j]);
        sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,2));
        sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,1));
        if(!(lane&3) && at<group && !isfinite(sum))atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_NUMERIC);
        if(!(lane&3) && at<group)((float*)a.sums.data)[(size_t)row*(a.dims/32)+(part*group+at)/32]=sum;
        if(at<group)lie_bf16_vector::store8((__nv_bfloat16*)a.output.data+(size_t)row*a.dims+part*group+at,packed[chunk]);
    }
}
template<unsigned STREAMS,unsigned D=0> __global__ void add(lie_cuda_stream_add_args a) {
    if(a.upstream_status.data && *(const unsigned*)a.upstream_status.data) {
        if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_UPSTREAM);
        return;
    }
    const unsigned dims=D?D:a.dims;
    unsigned row=blockIdx.x,at=blockIdx.y*256+threadIdx.x*4;uint2 values[STREAMS];bool invalid=false;
    uint2 embedding=lie_bf16_vector::load4((const __nv_bfloat16*)a.embedding.data+(size_t)row*dims+at);
#pragma unroll
    for(unsigned j=0;j<4;++j)invalid|=!isfinite(lie_bf16_vector::component(embedding,j));
#pragma unroll
    for(unsigned s=0;s<STREAMS;++s) {
        uint2 hidden=lie_bf16_vector::load4((const __nv_bfloat16*)a.hidden.data+((size_t)row*STREAMS+s)*dims+at);
        values[s]=make_uint2(add_pair(embedding.x,hidden.x),add_pair(embedding.y,hidden.y));
#pragma unroll
        for(unsigned j=0;j<4;++j)invalid|=!isfinite(lie_bf16_vector::component(hidden,j))||!isfinite(lie_bf16_vector::component(values[s],j));
    }
    if(__syncthreads_or(invalid)) {if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_NUMERIC);return;}
#pragma unroll
    for(unsigned s=0;s<STREAMS;++s)
        lie_bf16_vector::store4((__nv_bfloat16*)a.output.data+((size_t)row*STREAMS+s)*dims+at,values[s]);
}
template<unsigned STREAMS> void add_launch(const lie_cuda_stream_add_args &a) {
    dim3 grid(a.rows,a.dims/256);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.dims==2560)add<STREAMS,2560><<<grid,64,0,stream>>>(a);
    else add<STREAMS><<<grid,64,0,stream>>>(a);
}
lie_status result(cudaError_t c,lie_error *e) {
    if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA RMS/stream addition failed: %s; drain stream",cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
}
extern "C" lie_status lie_cuda_rmsnorm_enqueue(const lie_cuda_rmsnorm_args *a,lie_error *e) {
    lie_cuda_rmsnorm_sizes z;lie_status r=lie_cuda_rmsnorm_validate(a,&z,e);if(r!=LIE_OK)return r;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);
    if(c!=cudaSuccess)return result(c,e);
    dim3 grid(a->rows,a->dims/z.group);float reciprocal=1.f/(float)z.group;
    if(z.group==2560) {
        norm<4096,4,2560><<<grid,128,0,stream>>>(*a,z.group,reciprocal);
        return result(cudaGetLastError(),e);
    }
    if(z.group==10240) {
        norm<16384,8,10240><<<grid,256,0,stream>>>(*a,z.group,reciprocal);
        return result(cudaGetLastError(),e);
    }
#define RUN(B,W) norm<B,W><<<grid,W*32,0,stream>>>(*a,z.group,reciprocal)
    switch(z.block) {
        case 1024:RUN(1024,4);break;case 2048:RUN(2048,4);break;case 4096:RUN(4096,4);break;
        case 8192:RUN(8192,8);break;case 16384:RUN(16384,8);break;case 32768:RUN(32768,8);break;case 65536:RUN(65536,8);break;
    }
#undef RUN
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_stream_add_enqueue(const lie_cuda_stream_add_args *a,lie_error *e) {
    lie_cuda_stream_add_sizes z;lie_status r=lie_cuda_stream_add_validate(a,&z,e);if(r!=LIE_OK)return r;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);if(c!=cudaSuccess)return result(c,e);
    switch(a->streams) {
        case 1:add_launch<1>(*a);break;case 2:add_launch<2>(*a);break;
        case 4:add_launch<4>(*a);break;case 8:add_launch<8>(*a);break;
    }
    return result(cudaGetLastError(),e);
}
