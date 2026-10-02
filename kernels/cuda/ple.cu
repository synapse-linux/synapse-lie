// SPDX-License-Identifier: MIT
// PLE formulas/BF16 boundaries from TensorFold glue.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c. Copyright (c) 2026 TensorFold
// contributors; retained MIT notice in third_party/TensorFold-LICENSE.
// Native CUDA, bounded C17 submission, fault and candidate ownership: LIE.
#include "cuda_ple_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float div_full(float x,float y) { float z;asm("div.full.f32 %0, %1, %2;":"=f"(z):"f"(x),"f"(y));return z; }
__device__ float root(float x) { float z;asm("sqrt.approx.ftz.f32 %0, %1;":"=f"(z):"f"(x));return z; }
__device__ float exp_approx(float x) { float z,y=__fmul_rn(x,1.4426950408889634f);asm("ex2.approx.f32 %0, %1;":"=f"(z):"f"(y));return z; }
__device__ float load_bf(const lie_cuda_ple_args &a,unsigned which,size_t at) { return __bfloat162float(((const __nv_bfloat16*)a.buffers[which].data)[at]); }
__device__ float load_f(const lie_cuda_ple_args &a,unsigned which,size_t at) { return ((const float*)a.buffers[which].data)[at]; }
__device__ void put(const lie_cuda_ple_args &a,unsigned which,size_t at,float v) { ((__nv_bfloat16*)a.buffers[which].data)[at]=__float2bfloat16_rn(v); }
__device__ unsigned flag(const lie_cuda_ple_args &a,unsigned which) { return *(const unsigned*)a.buffers[which].data; }
__device__ void fault(const lie_cuda_ple_args &a,unsigned which,unsigned bits) { if(!threadIdx.x)atomicOr((unsigned*)a.buffers[which].data,bits); }
__device__ float warp_sum(float v) { for(unsigned n=16;n;n/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,n));return v; }
__device__ float block_sum(float v,float *scratch) {
    unsigned t=threadIdx.x;v=warp_sum(v);if(!(t%32))scratch[t/32]=v;__syncthreads();
    v=scratch[t%4];v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,2));v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,1));__syncthreads();return v;
}
__device__ float square4(const float *v) { return __fmaf_rn(v[3],v[3],__fmaf_rn(v[2],v[2],__fmaf_rn(v[0],v[0],__fmul_rn(v[1],v[1])))); }
__global__ void embed(lie_cuda_ple_args a) {
    if(flag(a,LIE_PLE_UPSTREAM_STATUS)) { fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_UPSTREAM);return; }
    size_t row=(size_t)blockIdx.x*a.heads+blockIdx.y;unsigned lane=threadIdx.x,groups=a.head_dim/32;
    for(unsigned g=0;g<groups;++g) {
        size_t element=row*a.head_dim+g*32+lane;
        unsigned q=(((const unsigned*)a.buffers[LIE_PLE_WORDS].data)[element/8]>>((element%8)*4))&15;
        float s=load_bf(a,LIE_PLE_SCALES,row*groups+g),b=load_bf(a,LIE_PLE_BIASES,row*groups+g),v=bf(__fmaf_rn((float)q,s,b));
        if(__any_sync(0xffffffffu,!isfinite(s)||!isfinite(b)||!isfinite(v))) { fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);continue; }
        put(a,LIE_PLE_X,element,v);float sum=warp_sum(v);
        if(!lane)((float*)a.buffers[LIE_PLE_XS].data)[row*groups+g]=sum;
        if(!isfinite(sum))fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);
    }
}
template<unsigned D> __global__ void gate(lie_cuda_ple_args a) {
    unsigned inherited=flag(a,LIE_PLE_EMBED_STATUS);if(inherited) { fault(a,LIE_PLE_GATE_STATUS,inherited);return; }
    __shared__ float scratch[4];unsigned row=blockIdx.x,t=threadIdx.x,dims=D?D:a.dims;size_t base=(size_t)row*a.streams*dims;
    for(unsigned s=0;s<a.streams;++s) {
        float kss=0,qss=0;bool invalid=false;
        for(unsigned c=0;c<dims/512;++c) {
            float k[4],h[4];
#pragma unroll
            for(unsigned j=0;j<4;++j) { size_t at=base+s*dims+c*512+t*4+j;k[j]=load_bf(a,LIE_PLE_KEYS,at);h[j]=load_bf(a,LIE_PLE_H,at);invalid|=!isfinite(k[j])||!isfinite(h[j]); }
            kss=__fadd_rn(kss,block_sum(square4(k),scratch));qss=__fadd_rn(qss,block_sum(square4(h),scratch));
        }
        // The captured compiler fuses (sum / D + epsilon) into FFMA with
        // the rounded reciprocal of constant D. Preserve that boundary.
        float kr=div_full(1.f,root(__fmaf_rn(kss,__fdiv_rn(1.f,(float)dims),a.epsilon))),qr=div_full(1.f,root(__fmaf_rn(qss,__fdiv_rn(1.f,(float)dims),a.epsilon)));
        invalid|=!isfinite(kss)||!isfinite(qss)||!isfinite(kr)||!isfinite(qr);
        float dot=0;
        for(unsigned c=0;c<dims/512;++c) {
            float v[4];
#pragma unroll
            for(unsigned j=0;j<4;++j) {
                unsigned e=s*dims+c*512+t*4+j;size_t at=base+e;
                float nk=load_f(a,LIE_PLE_NK,e),nq=load_f(a,LIE_PLE_NQ,e);
                float k=bf(__fmul_rn(__fmul_rn(load_bf(a,LIE_PLE_KEYS,at),kr),nk));
                float h=bf(__fmul_rn(__fmul_rn(load_bf(a,LIE_PLE_H,at),qr),nq));
                v[j]=bf(__fmul_rn(k,h));invalid|=!isfinite(nk)||!isfinite(nq)||!isfinite(k)||!isfinite(h)||!isfinite(v[j]);
            }
            dot=__fadd_rn(dot,block_sum(__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]),scratch));
        }
        float g=bf(div_full(dot,sqrtf((float)dims))),mag=root(fmaxf(fabsf(g),1.e-6f));
        g=bf(g>0?mag:g<0?-mag:0);float sg=bf(div_full(1.f,__fadd_rn(1.f,exp_approx(-g))));
        invalid|=!isfinite(dot)||!isfinite(g)||!isfinite(sg);
        if(__syncthreads_or(invalid)) { fault(a,LIE_PLE_GATE_STATUS,LIE_PLE_GATE);return; }
        float gss=0;
        for(unsigned c=0;c<dims/512;++c) {
            float v[4];
#pragma unroll
            for(unsigned j=0;j<4;++j) { unsigned d=c*512+t*4+j;float source=load_bf(a,LIE_PLE_VALUES,(size_t)row*dims+d);v[j]=bf(__fmul_rn(sg,source));invalid|=!isfinite(source)||!isfinite(v[j]);put(a,LIE_PLE_GATED,base+s*dims+d,v[j]); }
            gss=__fadd_rn(gss,block_sum(square4(v),scratch));
        }
        if(__syncthreads_or(invalid||!isfinite(gss))) { fault(a,LIE_PLE_GATE_STATUS,LIE_PLE_GATE);return; }
        if(!t)((float*)a.buffers[LIE_PLE_PSS].data)[row*a.streams+s]=gss;
    }
}
__device__ float normed(const lie_cuda_ple_args &a,unsigned row,unsigned e) {
    float pss=load_f(a,LIE_PLE_PSS,(size_t)row*a.streams+e/a.dims),n=load_f(a,LIE_PLE_NC,e);
    return bf(__fmul_rn(__fmul_rn(load_bf(a,LIE_PLE_GATED,(size_t)row*a.streams*a.dims+e),div_full(1.f,root(__fmaf_rn(pss,__fdiv_rn(1.f,(float)a.dims),a.epsilon)))),n));
}
__global__ void conv(lie_cuda_ple_args a) {
    unsigned inherited=flag(a,LIE_PLE_GATE_STATUS);if(inherited) { fault(a,LIE_PLE_STATUS,inherited);return; }
    unsigned row=blockIdx.x,wide=a.streams*a.dims,nt=(a.taps-1)*a.dilation;bool invalid=false;float out[4],own[4];
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        unsigned e=blockIdx.y*512+threadIdx.x*4+j;float acc=0,n=load_f(a,LIE_PLE_NC,e);invalid|=!isfinite(n);
        for(unsigned tap=0;tap<a.taps;++tap) {
            unsigned at=row+tap*a.dilation;float x=at<nt?load_bf(a,LIE_PLE_TAIL,(size_t)at*wide+e):normed(a,at-nt,e),w=load_bf(a,LIE_PLE_CW,(size_t)e*a.taps+tap);
            invalid|=!isfinite(x)||!isfinite(w);acc=__fadd_rn(acc,__fmul_rn(w,x));
        }
        float cv=bf(acc),act=bf(div_full(cv,__fadd_rn(1.f,exp_approx(-cv))));
        float g=load_bf(a,LIE_PLE_GATED,(size_t)row*wide+e),ple=bf(__fadd_rn(g,act)),h=load_bf(a,LIE_PLE_H,(size_t)row*wide+e);
        out[j]=bf(__fadd_rn(h,ple));own[j]=normed(a,row,e);
        invalid|=!isfinite(acc)||!isfinite(cv)||!isfinite(act)||!isfinite(ple)||!isfinite(h)||!isfinite(out[j])||!isfinite(own[j]);
    }
    if(__syncthreads_or(invalid)) { fault(a,LIE_PLE_STATUS,LIE_PLE_CONV);return; }
#pragma unroll
    for(unsigned j=0;j<4;++j) { size_t at=(size_t)row*wide+blockIdx.y*512+threadIdx.x*4+j;put(a,LIE_PLE_OUT,at,out[j]);put(a,LIE_PLE_NROW,at,own[j]); }
}
__global__ void prefix(lie_cuda_ple_args a,unsigned keep,__nv_bfloat16 *out) {
    if(flag(a,LIE_PLE_STATUS))return;
    size_t at=(size_t)blockIdx.x*256+threadIdx.x,wide=(size_t)a.streams*a.dims,nt=(a.taps-1)*a.dilation;if(at>=nt*wide)return;
    size_t row=at/wide+keep,e=at%wide;out[at]=row<nt?((const __nv_bfloat16*)a.buffers[LIE_PLE_TAIL].data)[row*wide+e]:((const __nv_bfloat16*)a.buffers[LIE_PLE_NROW].data)[(row-nt)*wide+e];
}
lie_status result(cudaError_t c,lie_error *e) { if(c==cudaSuccess)return LIE_OK;if(e)std::snprintf(e->message,sizeof(e->message),"CUDA PLE failed: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED; }
}
extern "C" lie_status lie_cuda_ple_embed(const lie_cuda_ple_args *a,lie_error *e) {
    cudaStream_t s=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->buffers[LIE_PLE_EMBED_STATUS].data,0,4,s);
    if(c==cudaSuccess) { embed<<<dim3(a->rows,a->heads),32,0,s>>>(*a);c=cudaGetLastError(); }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *a,lie_error *e) {
    cudaStream_t s=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->buffers[LIE_PLE_GATE_STATUS].data,0,4,s);
    if(c==cudaSuccess) { if(a->dims==2560)gate<2560><<<a->rows,128,0,s>>>(*a);else gate<0><<<a->rows,128,0,s>>>(*a);c=cudaGetLastError(); }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *a,lie_error *e) {
    cudaStream_t s=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->buffers[LIE_PLE_STATUS].data,0,4,s);
    if(c==cudaSuccess) { conv<<<dim3(a->rows,a->streams*a->dims/512),128,0,s>>>(*a);c=cudaGetLastError(); }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_prefix(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) {
    size_t n=(size_t)(a->taps-1)*a->dilation*a->streams*a->dims;if(!n)return LIE_OK;
    prefix<<<(unsigned)((n+255)/256),256,0,(cudaStream_t)a->stream>>>(*a,keep,(__nv_bfloat16*)out.data);return result(cudaGetLastError(),e);
}
