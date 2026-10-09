// SPDX-License-Identifier: MIT AND Apache-2.0
// PLE formulas/BF16 boundaries from TensorFold glue.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c. Copyright (c) 2026 TensorFold
// contributors; retained MIT notice in third_party/TensorFold-LICENSE.
// Current constant dispatch and affine4 word/layout flow follow frozen
// v0.6.1 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain its
// third_party/tensorfold-v061-path/{LICENSE,NOTICE}. The retained original
// _ple_embed TTGIR/PTX describes separate vector stores and column sums.
// Native CUDA, bounded C17 submission, fault and candidate ownership: LIE.
#include "cuda_ple_internal.h"
#include "bf16_vector.cuh"
#include "triton_f32.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float div_full(float x,float y) { return lie_triton_f32::divide(x,y); }
__device__ float root(float x) { return lie_triton_f32::sqrt_approx_ftz(x); }
__device__ float exp_approx(float x) { return lie_triton_f32::exp(x); }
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
template<unsigned HEADS,unsigned DH,bool SCALED> __global__ void embed(lie_cuda_ple_args a) {
    if(flag(a,LIE_PLE_UPSTREAM_STATUS)) { fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_UPSTREAM);return; }
    const unsigned heads=HEADS?HEADS:a.heads,dh=DH?DH:a.head_dim;
    size_t row=(size_t)blockIdx.x*heads+blockIdx.y;unsigned lane=threadIdx.x,groups=dh/32,g0=lane/4;
    // Original _ple_embed stores the four words of each group in a 128-byte
    // shared transpose. Its output and group-sum faces dequantize separately.
    __shared__ unsigned transposed_words[4][8];
    unsigned word=g0<groups?((const unsigned*)a.buffers[LIE_PLE_WORDS].data)[row*(dh/8)+lane]:0;
    transposed_words[lane&3u][g0]=word;
    __syncwarp();
    float scale=g0<groups?load_bf(a,LIE_PLE_SCALES,row*groups+g0):0;
    float bias=g0<groups?load_bf(a,LIE_PLE_BIASES,row*groups+g0):0;
    __nv_bfloat16 rounded[8];bool bad=!isfinite(scale)||!isfinite(bias);
#pragma unroll
    for(unsigned j=0;j<8;++j) {
        rounded[j]=__float2bfloat16_rn(__fmaf_rn((float)((word>>(j*4))&15),scale,bias));
        if constexpr(SCALED)rounded[j]=__float2bfloat16_rn(__fmul_rn(__bfloat162float(rounded[j]),a.embedding_scale));
        bad|=!isfinite(__bfloat162float(rounded[j]));
    }
    if(__any_sync(0xffffffffu,bad)) { fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);return; }
    if(g0<groups)lie_bf16_vector::store8((__nv_bfloat16*)a.buffers[LIE_PLE_X].data+row*dh+lane*8,
        make_uint4(lie_bf16_vector::pack2(rounded[0],rounded[1]),
                   lie_bf16_vector::pack2(rounded[2],rounded[3]),
                   lie_bf16_vector::pack2(rounded[4],rounded[5]),
                   lie_bf16_vector::pack2(rounded[6],rounded[7])));
    // The original transposed face assigns one channel of every group to
    // each lane, then reduces all 32 channels with XOR 16,8,4,2,1.
    bool sum_bad=false;
    unsigned sum_word=lane/8,nibble=(lane&7u)*4;
#pragma unroll
    for(unsigned g=0;g<groups;++g) {
        unsigned code=(transposed_words[sum_word][g]>>nibble)&15u;
        float group_scale=load_bf(a,LIE_PLE_SCALES,row*groups+g);
        float group_bias=load_bf(a,LIE_PLE_BIASES,row*groups+g);
        float value=bf(__fmaf_rn((float)code,group_scale,group_bias));
        if constexpr(SCALED)value=bf(__fmul_rn(value,a.embedding_scale));
        float sum=warp_sum(value);
        if(!lane) {
            ((float*)a.buffers[LIE_PLE_XS].data)[row*groups+g]=sum;
            sum_bad|=!isfinite(sum);
        }
    }
    if(__any_sync(0xffffffffu,sum_bad))fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);
}
// _ple_embed_bf16 at the same frozen v0.6.1 pin: one (row,head) program,
// eight masked groups of 32 BF16 values, optional F32 scale then BF16
// rounding, BF16 output and F32 sum of each rounded group. No dequantizer.
template<unsigned HEADS,unsigned DH,bool SCALED> __global__ void embed_bf16(lie_cuda_ple_args a) {
    if(flag(a,LIE_PLE_UPSTREAM_STATUS)) {fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_UPSTREAM);return;}
    const unsigned heads=HEADS?HEADS:a.heads,dh=DH?DH:a.head_dim,groups=dh/32,lane=threadIdx.x;
    size_t row=(size_t)blockIdx.x*heads+blockIdx.y;
    const __nv_bfloat16 *input=(const __nv_bfloat16 *)a.buffers[LIE_PLE_WORDS].data;
    __nv_bfloat16 values[8];bool invalid=false;
#pragma unroll
    for(unsigned g=0;g<8;++g) {
        values[g]=g<groups?input[row*dh+g*32+lane]:__float2bfloat16_rn(0.f);
        if constexpr(SCALED)values[g]=__float2bfloat16_rn(__fmul_rn(__bfloat162float(values[g]),a.embedding_scale));
        invalid|=!isfinite(__bfloat162float(values[g]));
    }
    if(__any_sync(0xffffffffu,invalid)) {fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);return;}
#pragma unroll
    for(unsigned g=0;g<8;++g)if(g<groups)
        ((__nv_bfloat16 *)a.buffers[LIE_PLE_X].data)[row*dh+g*32+lane]=values[g];
#pragma unroll
    for(unsigned g=0;g<8;++g)if(g<groups) {
        float sum=warp_sum(__bfloat162float(values[g]));
        if(!lane)((float *)a.buffers[LIE_PLE_XS].data)[row*groups+g]=sum;
        if(!isfinite(sum))fault(a,LIE_PLE_EMBED_STATUS,LIE_PLE_EMBED);
    }
}
template<unsigned D,unsigned S> __global__ void gate(lie_cuda_ple_args a) {
    unsigned inherited=flag(a,LIE_PLE_EMBED_STATUS);if(inherited) { fault(a,LIE_PLE_GATE_STATUS,inherited);return; }
    __shared__ float scratch[4];unsigned row=blockIdx.x,t=threadIdx.x,dims=D?D:a.dims,streams=S?S:a.streams;size_t base=(size_t)row*streams*dims;
#pragma unroll
    for(unsigned s=0;s<streams;++s) {
        float kss=0,qss=0;bool invalid=false;
        for(unsigned c=0;c<dims/512;++c) {
            float k[4],h[4];
            size_t at=base+s*dims+c*512+t*4;
            uint2 keys=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_KEYS].data+at);
            uint2 hidden=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_H].data+at);
#pragma unroll
            for(unsigned j=0;j<4;++j) {
                k[j]=lie_bf16_vector::component(keys,j);h[j]=lie_bf16_vector::component(hidden,j);
                invalid|=!isfinite(k[j])||!isfinite(h[j]);
            }
            kss=__fadd_rn(kss,block_sum(square4(k),scratch));qss=__fadd_rn(qss,block_sum(square4(h),scratch));
        }
        // The captured compiler fuses (sum / D + epsilon) into FFMA with
        // the rounded reciprocal of constant D. Preserve that boundary.
        float kr=lie_triton_f32::inverse_rms_fma(kss,__fdiv_rn(1.f,(float)dims),a.epsilon);
        float qr=lie_triton_f32::inverse_rms_fma(qss,__fdiv_rn(1.f,(float)dims),a.epsilon);
        invalid|=!isfinite(kss)||!isfinite(qss)||!isfinite(kr)||!isfinite(qr);
        float dot=0;
        for(unsigned c=0;c<dims/512;++c) {
            float v[4];
            unsigned e=s*dims+c*512+t*4;size_t at=base+e;
            uint2 key_words=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_KEYS].data+at);
            uint2 hidden_words=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_H].data+at);
            float4 norm_keys=lie_bf16_vector::load_float4((const float*)a.buffers[LIE_PLE_NK].data+e);
            float4 norm_queries=lie_bf16_vector::load_float4((const float*)a.buffers[LIE_PLE_NQ].data+e);
#pragma unroll
            for(unsigned j=0;j<4;j+=2) {
                float nk0=lie_bf16_vector::component(norm_keys,j),nk1=lie_bf16_vector::component(norm_keys,j+1);
                float nq0=lie_bf16_vector::component(norm_queries,j),nq1=lie_bf16_vector::component(norm_queries,j+1);
                float k0=lie_bf16_vector::component(key_words,j),k1=lie_bf16_vector::component(key_words,j+1);
                float h0=lie_bf16_vector::component(hidden_words,j),h1=lie_bf16_vector::component(hidden_words,j+1);
                unsigned keys=lie_bf16_vector::scale_round_pair(k0,k1,kr,nk0,nk1);
                unsigned queries=lie_bf16_vector::scale_round_pair(h0,h1,qr,nq0,nq1);
                unsigned products=lie_bf16_vector::multiply_pair(keys,queries);
                v[j]=lie_bf16_vector::component(products,0);
                v[j+1]=lie_bf16_vector::component(products,1);
                invalid|=!isfinite(nk0)||!isfinite(nk1)||!isfinite(nq0)||!isfinite(nq1)||
                         !isfinite(lie_bf16_vector::component(keys,0))||
                         !isfinite(lie_bf16_vector::component(keys,1))||
                         !isfinite(lie_bf16_vector::component(queries,0))||
                         !isfinite(lie_bf16_vector::component(queries,1))||
                         !isfinite(v[j])||!isfinite(v[j+1]);
            }
            // Retained _ple_gate PTX first adds the packed trailing BF16
            // products, then adds the first two products in order. This
            // FP32 tree matters for cancellation before the warp reduction.
            float local=__fadd_rn(v[2],v[3]);
            local=__fadd_rn(local,v[0]);
            local=__fadd_rn(local,v[1]);
            dot=__fadd_rn(dot,block_sum(local,scratch));
        }
        float g=bf(div_full(dot,sqrtf((float)dims))),mag=root(fmaxf(fabsf(g),1.e-6f));
        g=bf(g>0?mag:g<0?-mag:0);float sg=bf(div_full(1.f,__fadd_rn(1.f,exp_approx(-g))));
        invalid|=!isfinite(dot)||!isfinite(g)||!isfinite(sg);
        if(__syncthreads_or(invalid)) { fault(a,LIE_PLE_GATE_STATUS,LIE_PLE_GATE);return; }
        unsigned sg_bits=__bfloat16_as_ushort(__float2bfloat16_rn(sg));
        unsigned sg_pair=sg_bits|(sg_bits<<16);
        float gss=0;
        for(unsigned c=0;c<dims/512;++c) {
            float v[4];
            unsigned d=c*512+t*4;size_t at=(size_t)row*dims+d;
            uint2 values=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_VALUES].data+at);
            uint2 rounded=make_uint2(lie_bf16_vector::multiply_pair(values.x,sg_pair),
                                     lie_bf16_vector::multiply_pair(values.y,sg_pair));
#pragma unroll
            for(unsigned j=0;j<4;++j) {
                float source=lie_bf16_vector::component(values,j);
                v[j]=lie_bf16_vector::component(rounded,j);
                invalid|=!isfinite(source)||!isfinite(v[j]);
            }
            lie_bf16_vector::store4((__nv_bfloat16*)a.buffers[LIE_PLE_GATED].data+base+s*dims+d,
                                    rounded);
            gss=__fadd_rn(gss,block_sum(square4(v),scratch));
        }
        if(__syncthreads_or(invalid||!isfinite(gss))) { fault(a,LIE_PLE_GATE_STATUS,LIE_PLE_GATE);return; }
        if(!t)((float*)a.buffers[LIE_PLE_PSS].data)[row*streams+s]=gss;
    }
}
template<unsigned D,unsigned S,unsigned TAPS,unsigned DIL> __global__ void conv(lie_cuda_ple_args a) {
    unsigned inherited=flag(a,LIE_PLE_GATE_STATUS);if(inherited) { fault(a,LIE_PLE_STATUS,inherited);return; }
    const unsigned dims=D?D:a.dims,streams=S?S:a.streams,taps=TAPS?TAPS:a.taps,dil=DIL?DIL:a.dilation;
    unsigned row=blockIdx.x,wide=streams*dims,nt=(taps-1)*dil,base=blockIdx.y*512+threadIdx.x*4,stream_index=blockIdx.y*512/dims;
    bool invalid=false;float acc[4]={},n[4];
    float4 norms=lie_bf16_vector::load_float4((const float*)a.buffers[LIE_PLE_NC].data+base);
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        n[j]=lie_bf16_vector::component(norms,j);invalid|=!isfinite(n[j]);
    }
    // Original static tap loop encloses the complete BLOCK vector. The RMS
    // factor is shared by all four lane components, including current rows.
#pragma unroll
    for(unsigned tap=0;tap<taps;++tap) {
        unsigned at=row+tap*dil;float inv=0;
        if(at>=nt) {
            float pss=load_f(a,LIE_PLE_PSS,(size_t)(at-nt)*streams+stream_index);
            inv=lie_triton_f32::inverse_rms_fma(pss,__fdiv_rn(1.f,(float)dims),a.epsilon);
        }
        uint2 raw=at<nt?
            lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_TAIL].data+(size_t)at*wide+base):
            lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_GATED].data+(size_t)(at-nt)*wide+base);
        uint2 normalized=raw;
        if(at>=nt)normalized=make_uint2(
            lie_bf16_vector::scale_round_pair(lie_bf16_vector::component(raw,0),lie_bf16_vector::component(raw,1),inv,n[0],n[1]),
            lie_bf16_vector::scale_round_pair(lie_bf16_vector::component(raw,2),lie_bf16_vector::component(raw,3),inv,n[2],n[3]));
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            unsigned e=base+j;float x=lie_bf16_vector::component(normalized,j);
            float w=load_bf(a,LIE_PLE_CW,(size_t)e*taps+tap);
            // The retained original SM121 cubin contracts each ordered tap
            // product/accumulation into FFMA, including the first zero seed.
            invalid|=!isfinite(x)||!isfinite(w);acc[j]=__fmaf_rn(w,x,acc[j]);
        }
    }
    float pss=load_f(a,LIE_PLE_PSS,(size_t)row*streams+stream_index);
    float own_inv=lie_triton_f32::inverse_rms_fma(pss,__fdiv_rn(1.f,(float)dims),a.epsilon);
    size_t output_at=(size_t)row*wide+base;
    uint2 gated=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_GATED].data+output_at);
    uint2 hidden=lie_bf16_vector::load4((const __nv_bfloat16*)a.buffers[LIE_PLE_H].data+output_at);
    __nv_bfloat16 activated[4];
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        float cv=bf(acc[j]);activated[j]=__float2bfloat16_rn(div_full(cv,__fadd_rn(1.f,exp_approx(-cv))));
        invalid|=!isfinite(acc[j])||!isfinite(cv)||!isfinite(__bfloat162float(activated[j]));
    }
    uint2 acts=lie_bf16_vector::pack4(activated);
    uint2 ple=make_uint2(lie_bf16_vector::add_pair(gated.x,acts.x),lie_bf16_vector::add_pair(gated.y,acts.y));
    uint2 out=make_uint2(lie_bf16_vector::add_pair(hidden.x,ple.x),lie_bf16_vector::add_pair(hidden.y,ple.y));
    uint2 own=make_uint2(
        lie_bf16_vector::scale_round_pair(lie_bf16_vector::component(gated,0),lie_bf16_vector::component(gated,1),own_inv,n[0],n[1]),
        lie_bf16_vector::scale_round_pair(lie_bf16_vector::component(gated,2),lie_bf16_vector::component(gated,3),own_inv,n[2],n[3]));
#pragma unroll
    for(unsigned j=0;j<4;++j)
        invalid|=!isfinite(lie_bf16_vector::component(gated,j))||!isfinite(lie_bf16_vector::component(ple,j))||
                 !isfinite(lie_bf16_vector::component(hidden,j))||!isfinite(lie_bf16_vector::component(out,j))||
                 !isfinite(lie_bf16_vector::component(own,j));
    if(__syncthreads_or(invalid)) { fault(a,LIE_PLE_STATUS,LIE_PLE_CONV);return; }
    lie_bf16_vector::store4((__nv_bfloat16*)a.buffers[LIE_PLE_OUT].data+output_at,out);
    lie_bf16_vector::store4((__nv_bfloat16*)a.buffers[LIE_PLE_NROW].data+output_at,own);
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
    if(c==cudaSuccess) {
        if(a->table_bits==16) {
            if(a->embedding_scale==1.f) {
                if(a->heads==16 && a->head_dim==160)embed_bf16<16,160,false><<<dim3(a->rows,16),32,0,s>>>(*a);
                else embed_bf16<0,0,false><<<dim3(a->rows,a->heads),32,0,s>>>(*a);
            } else {
                if(a->heads==16 && a->head_dim==160)embed_bf16<16,160,true><<<dim3(a->rows,16),32,0,s>>>(*a);
                else embed_bf16<0,0,true><<<dim3(a->rows,a->heads),32,0,s>>>(*a);
            }
        } else if(a->embedding_scale==1.f) {
            if(a->heads==16 && a->head_dim==160)embed<16,160,false><<<dim3(a->rows,16),32,0,s>>>(*a);
            else embed<0,0,false><<<dim3(a->rows,a->heads),32,0,s>>>(*a);
        } else {
            if(a->heads==16 && a->head_dim==160)embed<16,160,true><<<dim3(a->rows,16),32,0,s>>>(*a);
            else embed<0,0,true><<<dim3(a->rows,a->heads),32,0,s>>>(*a);
        }
        c=cudaGetLastError();
    }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *a,lie_error *e) {
    cudaStream_t s=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->buffers[LIE_PLE_GATE_STATUS].data,0,4,s);
    if(c==cudaSuccess) {
        if(a->dims==2560 && a->streams==4)gate<2560,4><<<a->rows,128,0,s>>>(*a);
        else if(a->dims==2560)gate<2560,0><<<a->rows,128,0,s>>>(*a);
        else gate<0,0><<<a->rows,128,0,s>>>(*a);
        c=cudaGetLastError();
    }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *a,lie_error *e) {
    cudaStream_t s=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->buffers[LIE_PLE_STATUS].data,0,4,s);
    if(c==cudaSuccess) {
        if(a->dims==2560 && a->streams==4 && a->taps==4 && a->dilation==3)
            conv<2560,4,4,3><<<dim3(a->rows,20),128,0,s>>>(*a);
        else conv<0,0,0,0><<<dim3(a->rows,a->streams*a->dims/512),128,0,s>>>(*a);
        c=cudaGetLastError();
    }return result(c,e);
}
extern "C" lie_status lie_cuda_ple_prefix(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) {
    size_t n=(size_t)(a->taps-1)*a->dilation*a->streams*a->dims;if(!n)return LIE_OK;
    prefix<<<(unsigned)((n+255)/256),256,0,(cudaStream_t)a->stream>>>(*a,keep,(__nv_bfloat16*)out.data);return result(cudaGetLastError(),e);
}
