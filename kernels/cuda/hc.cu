// SPDX-License-Identifier: MIT
// CUDA translation of TensorFold family qwen4_exp/cuda/glue.py HC arithmetic,
// commit 191188075bca56a7c71074a79375eb4c1cb22e1c.
// Copyright (c) 2026 TensorFold contributors; see third_party/TensorFold-LICENSE.
// Checked C17 contracts and CUDA launch/layout: Synapse contributors.
#include "cuda_hc_internal.h"
#include "hc_reduce.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
using B=__nv_bfloat16;
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float sig(float x) { return 1.f/(1.f+__expf(-x)); }
using lie_hc_reduction::sum32_leader;
template<typename T> T *ptr(const lie_cuda_hc_args *a,unsigned i) { return (T*)a->buffers[i].data; }
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA HC failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
__global__ void writeback(lie_cuda_hc_writeback_args a,const unsigned *fault) {
    if (fault && *fault) return;
    unsigned row=blockIdx.x,chunk=blockIdx.y,t=threadIdx.x,d=chunk*256+t*4;
    const B *h=(const B*)a.h.data,*inj=(const B*)a.inject.data;B *hout=(B*)a.hout.data;
    float branch[4]={};
    #pragma unroll
    for (unsigned j=0;j<4;++j) {
        size_t at=(size_t)row*a.dims+d+j;
        if (a.mode==1) branch[j]=__bfloat162float(((const B*)a.branch.data)[at]);
        else if (a.mode==3) {
            const float *p=(const float*)a.branch.data;branch[j]=p[at];
            for (unsigned i=1;i<a.parts;++i) branch[j]+=p[(size_t)i*a.rows*a.dims+at];
            branch[j]=bf(branch[j]);
        } else if (a.mode==2) {
            for (unsigned i=0;i<a.slots;++i) {
                size_t pos=((size_t)row*a.slots+i)*a.dims+d+j;
                float y=a.y_f32?((const float*)a.y.data)[pos]:__bfloat162float(((const B*)a.y.data)[pos]);
                branch[j]=__fmaf_rn(y,((const float*)a.weights.data)[(size_t)row*a.slots+i],branch[j]);
            }
            branch[j]=bf(branch[j]);
        }
    }
    __shared__ float warp_sums[2];
    for (unsigned s=0;s<a.streams;++s) {
        float v[4];
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            size_t pos=((size_t)row*a.streams+s)*a.dims+d+j;v[j]=__bfloat162float(h[pos]);
            // The original Triton artifact contracts the BF16 branch blend
            // into one BF16 FMA, despite its source's intermediate cast.
            // Two explicit BF16 rounds produce different original weights'
            // next-HC inputs even when the projection is bit-identical.
            if (a.mode) v[j]=__bfloat162float(__hfma(__float2bfloat16_rn(branch[j]),inj[row*a.streams+s],h[pos]));
            hout[pos]=__float2bfloat16_rn(v[j]);
        }
        // Match the original two-warp, four-adjacent-elements layout. The
        // compiler starts with element1 then sequentially adds 0/2/3.
        float total=__fmul_rn(v[1],v[1]);
        total=__fmaf_rn(v[0],v[0],total);
        total=__fmaf_rn(v[2],v[2],total);
        total=__fmaf_rn(v[3],v[3],total);
        for (unsigned offset=16;offset;offset/=2)
            total=__fadd_rn(total,__shfl_xor_sync(0xffffffffu,total,offset));
        if (!(t&31)) warp_sums[t/32]=total;
        __syncthreads();
        if (!t) ((float*)a.pss.data)[((size_t)row*(a.dims/256)+chunk)*a.streams+s]=__fadd_rn(warp_sums[0],warp_sums[1]);
        __syncthreads();
    }
}
template<bool GUARDED>
__global__ void norm(const B *h,const float *pss,const float *scale,B *out,float *xs,
                     unsigned dims,unsigned streams,float eps,float reciprocal_dims,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    unsigned row=blockIdx.x,j=blockIdx.y,t=threadIdx.x,e=j*256+t,ss=e/dims;size_t at=(size_t)row*streams*dims+e;
    __shared__ float inv;
    if (!t) { float total=0;for (unsigned c=0;c<dims/256;++c) total+=pss[((size_t)row*(dims/256)+c)*streams+ss];inv=lie_hc_reduction::inverse_rms(total,reciprocal_dims,eps); }
    __syncthreads();float y=bf((__bfloat162float(h[at])*inv)*scale[e]);out[at]=__float2bfloat16_rn(y);
    float sum=sum32_leader(y);if (!(t%32)) xs[at/32]=sum;
}
template<bool GUARDED>
__global__ void act(const void *down,B *activation,float *xs,B *inject,unsigned rows,unsigned low,unsigned streams,
                    unsigned has_inject,unsigned prefill,unsigned parts,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    unsigned row=blockIdx.x,t=threadIdx.x,n=low+has_inject*streams;
    for (unsigned base=0;base<low;base+=128) {
        unsigned i=base+t;float v=0;
        if (i<low) {
            size_t at=(size_t)row*n+i;
            if (prefill) v=__bfloat162float(((const B*)down)[at]);
            else { v=((const float*)down)[at];for (unsigned p=1;p<parts;++p) v+=((const float*)down)[(size_t)p*rows*n+at];v=bf(v); }
            v=bf(v/streams);v=bf(v/(1.f+__expf(-v)));activation[(size_t)row*low+i]=__float2bfloat16_rn(v);
        }
        float sum=sum32_leader(v);if (!(t%32) && i<low) xs[(size_t)row*(low/32)+i/32]=sum;
    }
    if (has_inject && t<streams) {
        size_t at=(size_t)row*n+low+t;float v;
        if (prefill) v=__bfloat162float(((const B*)down)[at]);
        else { v=((const float*)down)[at];for (unsigned p=1;p<parts;++p) v+=((const float*)down)[(size_t)p*rows*n+at];v=bf(v); }
        v=bf(v/streams);inject[row*streams+t]=__float2bfloat16_rn(2.f*bf(sig(v)));
    }
}
template<bool GUARDED>
__global__ void mix(const B *up,const B *normed,B *out,float *xs,unsigned dims,unsigned streams,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    unsigned row=blockIdx.x,d=blockIdx.y*256+threadIdx.x;float total=0;
    for (unsigned s=0;s<streams;++s) {
        size_t at=((size_t)row*streams+s)*dims+d;
        total+=bf(bf(sig(__bfloat162float(up[at])))*__bfloat162float(normed[at]));
    }
    float m=bf(total/streams);out[(size_t)row*dims+d]=__float2bfloat16_rn(m);float sum=sum32_leader(m);
    if (!(threadIdx.x%32)) xs[(size_t)row*(dims/32)+d/32]=sum;
}
}
extern "C" lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *a,lie_error *e) {
    lie_cuda_hc_writeback_sizes s;lie_status status=lie_cuda_hc_writeback_validate(a,&s,e);if (status!=LIE_OK) return status;
    writeback<<<dim3(a->rows,a->dims/256),64,0,(cudaStream_t)a->stream>>>(*a,nullptr);return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span fault,lie_error *e) {
    lie_status s=lie_cuda_hc_writeback_guard_validate(a,fault,e);if (s!=LIE_OK) return s;
    writeback<<<dim3(a->rows,a->dims/256),64,0,(cudaStream_t)a->stream>>>(*a,(const unsigned*)fault.data);return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_hc_norm(const lie_cuda_hc_args *a,lie_error *e) {
    norm<false><<<dim3(a->rows,a->dims*a->streams/256),256,0,(cudaStream_t)a->stream>>>(ptr<B>(a,LIE_HC_H),ptr<float>(a,LIE_HC_PSS),ptr<float>(a,LIE_HC_SCALE),ptr<B>(a,LIE_HC_NORMED),ptr<float>(a,LIE_HC_NORM_SUMS),a->dims,a->streams,a->epsilon,1.f/(float)a->dims,nullptr);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_hc_act(const lie_cuda_hc_args *a,uint32_t parts,lie_error *e) {
    act<false><<<a->rows,128,0,(cudaStream_t)a->stream>>>(ptr<void>(a,LIE_HC_DOWN),ptr<B>(a,LIE_HC_ACT),ptr<float>(a,LIE_HC_ACT_SUMS),ptr<B>(a,LIE_HC_INJECT),a->rows,a->low,a->streams,a->has_inject,a->prefill,parts,nullptr);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_hc_mix(const lie_cuda_hc_args *a,lie_error *e) {
    mix<false><<<dim3(a->rows,a->dims/256),256,0,(cudaStream_t)a->stream>>>(ptr<B>(a,LIE_HC_UP),ptr<B>(a,LIE_HC_NORMED),ptr<B>(a,LIE_HC_MIXED),ptr<float>(a,LIE_HC_MIX_SUMS),a->dims,a->streams,nullptr);
    return result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    norm<true><<<dim3(a->rows,a->dims*a->streams/256),256,0,(cudaStream_t)a->stream>>>(ptr<B>(a,LIE_HC_H),ptr<float>(a,LIE_HC_PSS),ptr<float>(a,LIE_HC_SCALE),ptr<B>(a,LIE_HC_NORMED),ptr<float>(a,LIE_HC_NORM_SUMS),a->dims,a->streams,a->epsilon,1.f/(float)a->dims,(const unsigned*)guard.data);
    return result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_hc_act_guard(const lie_cuda_hc_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    act<true><<<a->rows,128,0,(cudaStream_t)a->stream>>>(ptr<void>(a,LIE_HC_DOWN),ptr<B>(a,LIE_HC_ACT),ptr<float>(a,LIE_HC_ACT_SUMS),ptr<B>(a,LIE_HC_INJECT),a->rows,a->low,a->streams,a->has_inject,a->prefill,parts,(const unsigned*)guard.data);
    return result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    mix<true><<<dim3(a->rows,a->dims/256),256,0,(cudaStream_t)a->stream>>>(ptr<B>(a,LIE_HC_UP),ptr<B>(a,LIE_HC_NORMED),ptr<B>(a,LIE_HC_MIXED),ptr<float>(a,LIE_HC_MIX_SUMS),a->dims,a->streams,(const unsigned*)guard.data);
    return result(cudaGetLastError(),e);
}
