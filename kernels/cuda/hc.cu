// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold family qwen4_exp/cuda/glue.py HC arithmetic,
// initial MIT basis 191188075bca56a7c71074a79375eb4c1cb22e1c; current separate
// norm/act/mix geometry and writeback constants from frozen
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Copyright (c) 2026 TensorFold contributors; retain TensorFold-LICENSE and
// third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
// Checked C17 contracts and CUDA launch/layout: Synapse contributors.
#include "cuda_hc_internal.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include "triton_f32.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
using B=__nv_bfloat16;
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float sig(float x) { return lie_triton_f32::sigmoid(x); }
using lie_hc_reduction::sum32_leader;
template<typename T> T *ptr(const lie_cuda_hc_args *a,unsigned i) { return (T*)a->buffers[i].data; }
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA HC failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
template<unsigned MODE,unsigned D,unsigned S,unsigned SLOTS,unsigned PARTS,bool Y_F32>
__global__ void writeback(lie_cuda_hc_writeback_args a,const unsigned *fault) {
    if (fault && *fault) return;
    const unsigned dims=D?D:a.dims,streams=S?S:a.streams,slots=SLOTS?SLOTS:a.slots,parts=PARTS?PARTS:a.parts;
    unsigned row=blockIdx.x,chunk=blockIdx.y,t=threadIdx.x,d=chunk*256+t*4;
    const B *h=(const B*)a.h.data,*inj=(const B*)a.inject.data;B *hout=(B*)a.hout.data;
    B branch[4];
    size_t at=(size_t)row*dims+d;
    if constexpr(MODE==1) {
        uint2 v=lie_bf16_vector::load4((const B*)a.branch.data+at);
#pragma unroll
        for(unsigned j=0;j<4;++j)branch[j]=lie_bf16_vector::element(v,j);
    } else if constexpr(MODE==3) {
        const float *p=(const float*)a.branch.data;float4 v=lie_bf16_vector::load_float4(p+at);float acc[4];
#pragma unroll
        for(unsigned j=0;j<4;++j)acc[j]=lie_bf16_vector::component(v,j);
#pragma unroll
        for(unsigned i=1;i<parts;++i) {
            v=lie_bf16_vector::load_float4(p+(size_t)i*a.rows*dims+at);
#pragma unroll
            for(unsigned j=0;j<4;++j)acc[j]=__fadd_rn(acc[j],lie_bf16_vector::component(v,j));
        }
#pragma unroll
        for(unsigned j=0;j<4;++j)branch[j]=__float2bfloat16_rn(acc[j]);
    } else if constexpr(MODE==2) {
        float acc[4]={};
#pragma unroll
        for(unsigned i=0;i<slots;++i) {
            size_t pos=((size_t)row*slots+i)*dims+d;float4 v;
            if constexpr(Y_F32)v=lie_bf16_vector::load_float4((const float*)a.y.data+pos);
            else {
                uint2 bits=lie_bf16_vector::load4((const B*)a.y.data+pos);
                v=make_float4(lie_bf16_vector::component(bits,0),lie_bf16_vector::component(bits,1),
                    lie_bf16_vector::component(bits,2),lie_bf16_vector::component(bits,3));
            }
            float weight=((const float*)a.weights.data)[(size_t)row*slots+i];
#pragma unroll
            for(unsigned j=0;j<4;++j)acc[j]=__fmaf_rn(lie_bf16_vector::component(v,j),weight,acc[j]);
        }
#pragma unroll
        for(unsigned j=0;j<4;++j)branch[j]=__float2bfloat16_rn(acc[j]);
    }
    __shared__ float warp_sums[2];
#pragma unroll
    for (unsigned s=0;s<streams;++s) {
        size_t pos=((size_t)row*streams+s)*dims+d;uint2 input=lie_bf16_vector::load4(h+pos);float v[4];B output[4];
        B injection;if constexpr(MODE)injection=inj[row*streams+s];
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            output[j]=lie_bf16_vector::element(input,j);
            // The original Triton artifact contracts the BF16 branch blend
            // into one BF16 FMA, despite its source's intermediate cast.
            // Two explicit BF16 rounds produce different original weights'
            // next-HC inputs even when the projection is bit-identical.
            if constexpr(MODE)output[j]=__hfma(branch[j],injection,output[j]);
            v[j]=__bfloat162float(output[j]);
        }
        if(MODE || hout!=h)lie_bf16_vector::store4(hout+pos,lie_bf16_vector::pack4(output));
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
        if (!t) ((float*)a.pss.data)[((size_t)row*(dims/256)+chunk)*streams+s]=__fadd_rn(warp_sums[0],warp_sums[1]);
        __syncthreads();
    }
}
template<unsigned MODE,unsigned SLOTS=0,unsigned PARTS=0,bool Y_F32=false>
void writeback_launch(const lie_cuda_hc_writeback_args &a,const unsigned *guard) {
    dim3 grid(a.rows,a.dims/256);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.dims==2560 && a.streams==4)
        writeback<MODE,2560,4,SLOTS,PARTS,Y_F32><<<grid,64,0,stream>>>(a,guard);
    else writeback<MODE,0,0,SLOTS,PARTS,Y_F32><<<grid,64,0,stream>>>(a,guard);
}
template<bool Y_F32> void writeback_slots(const lie_cuda_hc_writeback_args &a,const unsigned *guard) {
    if(a.slots==11)writeback_launch<2,11,0,Y_F32>(a,guard);
    else writeback_launch<2,0,0,Y_F32>(a,guard);
}
cudaError_t writeback_dispatch(const lie_cuda_hc_writeback_args &a,const unsigned *guard) {
    switch(a.mode) {
        case 0:writeback_launch<0>(a,guard);break;
        case 1:writeback_launch<1>(a,guard);break;
        case 2:if(a.y_f32)writeback_slots<true>(a,guard);else writeback_slots<false>(a,guard);break;
        case 3:
#define PART(n) case n:writeback_launch<3,0,n>(a,guard);break
            switch(a.parts) { PART(1);PART(2);PART(4);PART(8);PART(16);PART(32);
                default:writeback_launch<3>(a,guard);break; }
#undef PART
            break;
    }
    return cudaGetLastError();
}
template<bool GUARDED,unsigned DIMS=0,unsigned STREAMS=0>
__global__ void norm512(const B *h,const float *pss,const float *scale,B *out,float *xs,
                       unsigned dimensions,unsigned stream_count,float eps,float reciprocal_dims,const unsigned *guard) {
    if constexpr(GUARDED) {if(*guard)return;}
    unsigned dims=DIMS?DIMS:dimensions,streams=STREAMS?STREAMS:stream_count;
    unsigned row=blockIdx.x,j=blockIdx.y,t=threadIdx.x,e=j*512+t*4,ss=(j*512)/dims;
    size_t at=(size_t)row*streams*dims+e;__shared__ float inv;
    if(!t) {
        float total=0;
        for(unsigned c=0;c<dims/256;++c)total=__fadd_rn(total,pss[((size_t)row*(dims/256)+c)*streams+ss]);
        inv=lie_hc_reduction::inverse_rms(total,reciprocal_dims,eps);
    }
    __syncthreads();float y[4];B rounded[4];uint2 input=lie_bf16_vector::load4(h+at);
    float4 weights=lie_bf16_vector::load_float4(scale+e);
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        rounded[i]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(lie_bf16_vector::component(input,i),inv),lie_bf16_vector::component(weights,i)));
        y[i]=__bfloat162float(rounded[i]);
    }
    lie_bf16_vector::store4(out+at,lie_bf16_vector::pack4(rounded));
    float sum=lie_hc_reduction::sum32_four(y);
    if(!(t&7))xs[at/32]=sum;
}
template<bool GUARDED,bool ROUND_INPUT>
__global__ void act_scalar(const void *down,B *activation,float *xs,B *inject,unsigned rows,unsigned low,unsigned streams,
                    unsigned has_inject,unsigned prefill,unsigned parts,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    unsigned row=blockIdx.x,t=threadIdx.x,n=low+has_inject*streams;
    for (unsigned base=0;base<low;base+=128) {
        unsigned i=base+t;float v=0;
        if (i<low) {
            size_t at=(size_t)row*n+i;
            if (prefill) v=__bfloat162float(((const B*)down)[at]);
            else {
                v=((const float*)down)[at];
                for (unsigned p=1;p<parts;++p)v+=((const float*)down)[(size_t)p*rows*n+at];
                if constexpr(ROUND_INPUT)v=bf(v);
            }
            v=bf(lie_triton_f32::divide(v,(float)streams));v=bf(lie_triton_f32::silu(v));activation[(size_t)row*low+i]=__float2bfloat16_rn(v);
        }
        float sum=sum32_leader(v);if (!(t%32) && i<low) xs[(size_t)row*(low/32)+i/32]=sum;
    }
    if (has_inject && t<streams) {
        size_t at=(size_t)row*n+low+t;float v;
        if (prefill) v=__bfloat162float(((const B*)down)[at]);
        else {
            v=((const float*)down)[at];
            for (unsigned p=1;p<parts;++p)v+=((const float*)down)[(size_t)p*rows*n+at];
            if constexpr(ROUND_INPUT)v=bf(v);
        }
        v=bf(lie_triton_f32::divide(v,(float)streams));inject[row*streams+t]=__float2bfloat16_rn(2.f*bf(sig(v)));
    }
}
template<bool GUARDED,bool PREFILL,bool INJECT>
__global__ void act320(const void *down,B *activation,float *xs,B *inject,unsigned rows,const unsigned *guard) {
    if constexpr(GUARDED) {if(*guard)return;}
    constexpr unsigned LOW=320,STREAMS=4,NDN=LOW+(INJECT?STREAMS:0);
    unsigned row=blockIdx.x,t=threadIdx.x;float values[4]={};
    if(t*4<LOW) {
        size_t at=(size_t)row*NDN+t*4;float down_values[4];
        if constexpr(PREFILL) {
            uint2 input=lie_bf16_vector::load4((const B*)down+at);
#pragma unroll
            for(unsigned j=0;j<4;++j)down_values[j]=lie_bf16_vector::component(input,j);
        } else {
            float4 input=lie_bf16_vector::load_float4((const float*)down+at);
#pragma unroll
            for(unsigned j=0;j<4;++j)down_values[j]=lie_bf16_vector::component(input,j);
#pragma unroll
            for(unsigned p=1;p<32;++p) {
                input=lie_bf16_vector::load_float4((const float*)down+(size_t)p*rows*NDN+at);
#pragma unroll
                for(unsigned j=0;j<4;++j)down_values[j]=__fadd_rn(down_values[j],lie_bf16_vector::component(input,j));
            }
#pragma unroll
            for(unsigned j=0;j<4;++j)down_values[j]=bf(down_values[j]);
        }
        B rounded[4];
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            float value=down_values[j];
            value=bf(__fmul_rn(value,1.f/STREAMS));
            rounded[j]=__float2bfloat16_rn(lie_triton_f32::silu(value));
            values[j]=__bfloat162float(rounded[j]);
        }
        lie_bf16_vector::store4(activation+(size_t)row*LOW+t*4,lie_bf16_vector::pack4(rounded));
    }
    float sum=lie_hc_reduction::sum32_four(values);
    if(!(t&7) && t*4<LOW)xs[(size_t)row*(LOW/32)+t/8]=sum;
    if constexpr(INJECT) {
        if(t<STREAMS) {
            size_t at=(size_t)row*NDN+LOW+t;float value;
            if constexpr(PREFILL)value=__bfloat162float(((const B*)down)[at]);
            else {
                value=((const float*)down)[at];
#pragma unroll
                for(unsigned p=1;p<32;++p)value=__fadd_rn(value,((const float*)down)[(size_t)p*rows*NDN+at]);
                value=bf(value);
            }
            value=bf(__fmul_rn(value,1.f/STREAMS));
            inject[row*STREAMS+t]=__float2bfloat16_rn(2.f*bf(sig(value)));
        }
    }
}
template<unsigned STREAMS,bool GUARDED>
__global__ void mix(const B *up,const B *normed,B *out,float *xs,unsigned dims,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    unsigned row=blockIdx.x,d=blockIdx.y*256+threadIdx.x*4;float total[4]={};
#pragma unroll
    for(unsigned s=0;s<STREAMS;++s) {
        size_t at=((size_t)row*STREAMS+s)*dims+d;
        uint2 up_values=lie_bf16_vector::load4(up+at),norm_values=lie_bf16_vector::load4(normed+at);
#pragma unroll
        for(unsigned i=0;i<4;++i) {
            float value=bf(__fmul_rn(bf(sig(lie_bf16_vector::component(up_values,i))),lie_bf16_vector::component(norm_values,i)));
            total[i]=__fadd_rn(total[i],value);
        }
    }
    float mixed[4];B rounded[4];
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        rounded[i]=__float2bfloat16_rn(__fmul_rn(total[i],1.f/STREAMS));
        mixed[i]=__bfloat162float(rounded[i]);
    }
    lie_bf16_vector::store4(out+(size_t)row*dims+d,lie_bf16_vector::pack4(rounded));
    float sum=lie_hc_reduction::sum32_four(mixed);
    if(!(threadIdx.x&7))xs[(size_t)row*(dims/32)+d/32]=sum;
}
template<bool GUARDED> lie_status norm_launch(const lie_cuda_hc_args *a,const unsigned *guard,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->stream;
    /* The checked contract admits dims divisible by 512, so an original
     * 512-value block stays inside one stream. Retain selected constant D/S. */
    if(a->dims==2560 && a->streams==4)
        norm512<GUARDED,2560,4><<<dim3(a->rows,2560*4/512),128,0,stream>>>(ptr<B>(a,LIE_HC_H),ptr<float>(a,LIE_HC_PSS),ptr<float>(a,LIE_HC_SCALE),ptr<B>(a,LIE_HC_NORMED),ptr<float>(a,LIE_HC_NORM_SUMS),a->dims,a->streams,a->epsilon,1.f/(float)a->dims,guard);
    else
        norm512<GUARDED><<<dim3(a->rows,a->dims*a->streams/512),128,0,stream>>>(ptr<B>(a,LIE_HC_H),ptr<float>(a,LIE_HC_PSS),ptr<float>(a,LIE_HC_SCALE),ptr<B>(a,LIE_HC_NORMED),ptr<float>(a,LIE_HC_NORM_SUMS),a->dims,a->streams,a->epsilon,1.f/(float)a->dims,guard);
    return result(cudaGetLastError(),e);
}
template<bool GUARDED,bool ROUND_INPUT=true>
lie_status act_launch(const lie_cuda_hc_args *a,unsigned parts,const unsigned *guard,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->stream;
    if(a->low==320 && a->streams==4 && (a->prefill || parts==32)) {
#define RUN(P,I) act320<GUARDED,P,I><<<a->rows,128,0,stream>>>(ptr<void>(a,LIE_HC_DOWN),ptr<B>(a,LIE_HC_ACT),ptr<float>(a,LIE_HC_ACT_SUMS),ptr<B>(a,LIE_HC_INJECT),a->rows,guard)
        if(a->prefill) {if(a->has_inject) {RUN(true,true);}else {RUN(true,false);}}
        else {if(a->has_inject) {RUN(false,true);}else {RUN(false,false);}}
#undef RUN
    } else
        act_scalar<GUARDED,ROUND_INPUT><<<a->rows,128,0,stream>>>(ptr<void>(a,LIE_HC_DOWN),ptr<B>(a,LIE_HC_ACT),ptr<float>(a,LIE_HC_ACT_SUMS),ptr<B>(a,LIE_HC_INJECT),a->rows,a->low,a->streams,a->has_inject,a->prefill,parts,guard);
    return result(cudaGetLastError(),e);
}
template<bool GUARDED> lie_status mix_launch(const lie_cuda_hc_args *a,const unsigned *guard,lie_error *e) {
    dim3 grid(a->rows,a->dims/256);cudaStream_t stream=(cudaStream_t)a->stream;
#define RUN(S) mix<S,GUARDED><<<grid,64,0,stream>>>(ptr<B>(a,LIE_HC_UP),ptr<B>(a,LIE_HC_NORMED),ptr<B>(a,LIE_HC_MIXED),ptr<float>(a,LIE_HC_MIX_SUMS),a->dims,guard)
    switch(a->streams) {
        case 1:RUN(1);break;case 2:RUN(2);break;case 4:RUN(4);break;case 8:RUN(8);break;
        default:if(e)std::snprintf(e->message,sizeof(e->message),"Unsupported HC stream mix count");return LIE_INVALID;
    }
#undef RUN
    return result(cudaGetLastError(),e);
}
}
extern "C" lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *a,lie_error *e) {
    lie_cuda_hc_writeback_sizes s;lie_status status=lie_cuda_hc_writeback_validate(a,&s,e);if (status!=LIE_OK) return status;
    return result(writeback_dispatch(*a,nullptr),e);
}
extern "C" lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span fault,lie_error *e) {
    lie_status s=lie_cuda_hc_writeback_guard_validate(a,fault,e);if (s!=LIE_OK) return s;
    return result(writeback_dispatch(*a,(const unsigned*)fault.data),e);
}
extern "C" lie_status lie_cuda_hc_norm(const lie_cuda_hc_args *a,lie_error *e) {
    return norm_launch<false>(a,nullptr,e);
}
extern "C" lie_status lie_cuda_hc_act(const lie_cuda_hc_args *a,uint32_t parts,lie_error *e) {
    return act_launch<false>(a,parts,nullptr,e);
}
extern "C" lie_status lie_cuda_hc_act_f32(const lie_cuda_hc_args *a,lie_error *e) {
    if(!a || a->prefill) {
        if(e)std::snprintf(e->message,sizeof(e->message),"F32 HC activation requires a decode-layout down projection");
        return LIE_INVALID;
    }
    // TensorFold _readout_b16 passes the BF16 matmul's F32 result directly to
    // _hc_act: divide first, then round to BF16. QMM's path keeps its earlier
    // BF16 rounding in lie_cuda_hc_act.
    return act_launch<false,false>(a,1,nullptr,e);
}
extern "C" lie_status lie_cuda_hc_mix(const lie_cuda_hc_args *a,lie_error *e) {
    return mix_launch<false>(a,nullptr,e);
}

extern "C" lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    return norm_launch<true>(a,(const unsigned*)guard.data,e);
}

extern "C" lie_status lie_cuda_hc_act_guard(const lie_cuda_hc_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    return act_launch<true>(a,parts,(const unsigned*)guard.data,e);
}

extern "C" lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    return mix_launch<true>(a,(const unsigned*)guard.data,e);
}
