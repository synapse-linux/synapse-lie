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
#include "lie/cuda_rmsnorm.h"
#include "hc_reduce.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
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
    for(unsigned j=0;j<COUNT;++j) {
        unsigned i=t*8+(j/8)*THREADS*8+j%8;
        x[j]=i<group?__bfloat162float(((const __nv_bfloat16*)a.input.data)[(size_t)row*a.input_stride+part*group+i]):0.f;
        invalid|=!isfinite(x[j]);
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
#pragma unroll
    for(unsigned j=0;j<COUNT;++j) {
        unsigned i=t*8+(j/8)*THREADS*8+j%8;
        float w=i<group?((const float*)a.scale.data)[part*group+i]:0.f;
        y[j]=__bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(x[j],inv),w)));
        invalid|=!isfinite(w)||!isfinite(y[j]);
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
#pragma unroll
        for(unsigned j=0;j<8;++j)if(at+j<group)
            ((__nv_bfloat16*)a.output.data)[(size_t)row*a.dims+part*group+at+j]=__float2bfloat16_rn(y[chunk*8+j]);
    }
}
template<unsigned STREAMS,unsigned D=0> __global__ void add(lie_cuda_stream_add_args a) {
    if(a.upstream_status.data && *(const unsigned*)a.upstream_status.data) {
        if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_UPSTREAM);
        return;
    }
    const unsigned dims=D?D:a.dims;
    unsigned row=blockIdx.x,at=blockIdx.y*256+threadIdx.x*4;float values[STREAMS][4];bool invalid=false;
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        float e=__bfloat162float(((const __nv_bfloat16*)a.embedding.data)[(size_t)row*dims+at+j]);invalid|=!isfinite(e);
#pragma unroll
        for(unsigned s=0;s<STREAMS;++s) {
            float h=__bfloat162float(((const __nv_bfloat16*)a.hidden.data)[((size_t)row*STREAMS+s)*dims+at+j]);
            values[s][j]=__bfloat162float(__float2bfloat16_rn(__fadd_rn(e,h)));invalid|=!isfinite(h)||!isfinite(values[s][j]);
        }
    }
    if(__syncthreads_or(invalid)) {if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_RMS_NUMERIC);return;}
#pragma unroll
    for(unsigned s=0;s<STREAMS;++s)
#pragma unroll
        for(unsigned j=0;j<4;++j)((__nv_bfloat16*)a.output.data)[((size_t)row*STREAMS+s)*dims+at+j]=__float2bfloat16_rn(values[s][j]);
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
