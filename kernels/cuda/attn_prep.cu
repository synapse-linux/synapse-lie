// SPDX-License-Identifier: MIT AND Apache-2.0
// Multi-table and constexpr BITS/MODE dispatch follow frozen TensorFold
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
// retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Prior MIT body below.
// Numerical preparation translated from TensorFold glue.py (_attn_prep),
// 191188075bca56a7c71074a79375eb4c1cb22e1c; rotary image/text modes from MiaAI
// recipe c506d4c1498a32be7f8f9bd5555a2105caea9c10 patch 0008.
// Copyright (c) 2026 TensorFold contributors; Copyright (c) 2026 MiaAI-Lab.
// See third_party/TensorFold-LICENSE and third_party/MiaAI-TensorFold-LICENSE.
// C contracts, candidate ownership and numerical guards are LIE-owned.
// Original _prep_row partner load/normalization is retained explicitly;
// no normalized-channel shuffle replaces that producer. Native vector input
// widths and installed math remain deferred acceptance gates.
#include "lie/cuda_attn_prep.h"
#include "attn_multi_tables.cuh"
#include "bf16_vector.cuh"
#include "kv_math.cuh"
#include "rope_math.cuh"
#include "triton_f32.cuh"
#include <cuda_bf16.h>
#include <cstdio>
namespace {
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
using bf16=__nv_bfloat16;
__device__ __forceinline__ void projected4(float (&x)[4],const bf16 *p,bool live,bool &bad) {
    uint2 input=make_uint2(0,0);
    if(live) {
        if(!((uintptr_t)p&7u))input=*(const uint2*)p;
        else {const unsigned *v=(const unsigned*)p;input=make_uint2(v[0],v[1]);}
    }
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        unsigned word=i<2?input.x:input.y;
        x[i]=__bfloat162float(__ushort_as_bfloat16((unsigned short)(word>>((i&1u)*16))));
        bad|=!isfinite(x[i]);
    }
}
__device__ __forceinline__ bool nonfinite4(uint2 raw) {
    bool bad=false;
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        const unsigned word=i<2?raw.x:raw.y;
        const unsigned bits=(word>>((i&1u)*16))&0xffffu;
        bad|=(bits&0x7f80u)==0x7f80u;
    }
    return bad;
}
__device__ __forceinline__ void normalize4(float (&n)[4],float (&x)[4],
        const float *weights,unsigned column,unsigned width,float inv,bool &bad) {
#pragma unroll
    for(unsigned pair=0;pair<2;++pair) {
        unsigned i=2*pair;
        float w0=column+i<width?weights[column+i]:0;
        float w1=column+i+1<width?weights[column+i+1]:0;
        bad|=!isfinite(w0) || !isfinite(w1);
        unsigned bits=lie_bf16_vector::scale_round_pair(x[i],x[i+1],inv,w0,w1);
        n[i]=__bfloat162float(lie_bf16_vector::element(bits,0));
        n[i+1]=__bfloat162float(lie_bf16_vector::element(bits,1));
        bad|=!isfinite(n[i]) || !isfinite(n[i+1]);
    }
}
template<unsigned BITS,unsigned MODE>
__device__ __forceinline__ void prep_row(lie_cuda_attn_prep_args a,unsigned pos) {
    static_assert((BITS==0 || BITS==4 || BITS==8) && MODE<=2);
    unsigned t=threadIdx.x,h=blockIdx.y,r=blockIdx.x,*status=(unsigned*)a.status.data;
    const __nv_bfloat16 *p=(const __nv_bfloat16*)a.projected.data+(size_t)r*13952;
    if (h==30) {
        // Original IKC is a raw BF16 copy. Inspect the bits for LIE's fault
        // guard without converting and re-rounding the stored tensor.
        uint2 raw=make_uint2(0,0);bool bad=false;
        if(t<32)raw=lie_bf16_vector::load4(p+13824+t*4);
        bad=nonfinite4(raw);
        if (__syncthreads_or(bad)) { if (!t) atomicOr(status,LIE_ATTN_PREP_NUMERIC);return; }
        if(t<32)lie_bf16_vector::store4((bf16*)a.index_keys.data+(size_t)pos*128+t*4,raw);
        return;
    }
    unsigned width=h<26?256:128,src=h<24?h*512:h<26?12288+(h-24)*256:13312+(h-26)*128;
    const float *w=(const float*)(h<24?a.q_scale.data:h<26?a.k_scale.data:a.i_scale.data);
    unsigned column=t*4;float x[4],n[4];bool bad=false;
    projected4(x,p+src+(column<width?column:0),column<width,bad);
    // The retained original SM121 _attn_prep cubin executes x1*x1 first,
    // then dependent FFMA for x0, x2 and x3. The previous native last term
    // forced an extra FMUL/FADD rounding boundary.
    float sum=__fmul_rn(x[1],x[1]);
    sum=__fmaf_rn(x[0],x[0],sum);
    sum=__fmaf_rn(x[2],x[2],sum);
    sum=__fmaf_rn(x[3],x[3],sum);
    for (unsigned step=16;step;step/=2) sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,step));
    __shared__ float sums[2];if (!(t%32)) sums[t/32]=sum;__syncthreads();sum=__fadd_rn(sums[0],sums[1]);
    float inv=lie_triton_f32::inverse_rms_divide(sum,(float)width,a.epsilon);bad|=!isfinite(sum) || !isfinite(inv);
    normalize4(n,x,w,column,width,inv,bad);
    // Current original _prep_row reads projected partner values and weights
    // after xn, then uses the same rinv with its own BF16 boundary. Masked
    // indexer lanes never form a partner load beyond the logical head width.
    unsigned partner=column<32?column+32:column<64?column-32:column;
    float xp[4],xpn[4];
    projected4(xp,p+src+(column<width?partner:0),column<width,bad);
    normalize4(xpn,xp,w,partner,width,inv,bad);
    long long positions[3]={(long long)pos,(long long)pos,(long long)pos};
    if constexpr(MODE==1) { long long v=(long long)pos+*(const int*)a.delta.data;positions[0]=positions[1]=positions[2]=v; }
    else if constexpr(MODE==2) for (unsigned i=0;i<3;++i) positions[i]=((const int*)a.rope.data)[(size_t)pos*3+i];
    bool rotary_bad=false;for (unsigned i=0;i<3;++i) rotary_bad|=positions[i]<0 || positions[i]>16777215;
    float rotated[4];
#pragma unroll
    for (unsigned pair=0;pair<2;++pair) {
        unsigned d=column+2*pair;
        if (d<64) {
            long long selected[2];float frequency[2];
#pragma unroll
            for(unsigned lane=0;lane<2;++lane) {
                unsigned j=(d+lane)%32;selected[lane]=positions[0];
                if constexpr(MODE==2) {
                    unsigned axis=j%3==1 && j<3*a.section_h?1:j%3==2 && j<3*a.section_w?2:0;
                    selected[lane]=positions[axis];
                }
                frequency[lane]=((const float*)a.inv_freq.data)[j];bad|=!isfinite(frequency[lane]);
            }
            lie_rope::rotate_pair(n+2*pair,xpn+2*pair,selected,frequency,d>=32,rotated+2*pair);
        } else {
            rotated[2*pair]=n[2*pair];rotated[2*pair+1]=n[2*pair+1];
        }
    }
    unsigned rounded[2];
#pragma unroll
    for (unsigned pair=0;pair<2;++pair) {
        rounded[pair]=lie_bf16_vector::pack_pair(rotated[2*pair],rotated[2*pair+1]);
    }
    // Only quantized Q/K consumers call out.to(float32) in the original.
    // BF16 Q/K and index-query publication keep the rounded words unchanged.
    bad|=nonfinite4(make_uint2(rounded[0],rounded[1]));
    if constexpr(BITS) if(h<26) {
#pragma unroll
        for(unsigned pair=0;pair<2;++pair) {
            rotated[2*pair]=__bfloat162float(lie_bf16_vector::element(rounded[pair],0));
            rotated[2*pair+1]=__bfloat162float(lie_bf16_vector::element(rounded[pair],1));
        }
    }
    float values[4]={};signed char kc[4],vc[4];unsigned char k4[2],v4[2];uint2 raw_v=make_uint2(0,0);
    __half ks=__float2half_rn(0),vs=ks;bool scale_bad=false;
    if (h<24 && BITS) {
        lie_kv::h32(rotated);
#pragma unroll
        for (unsigned i=0;i<4;++i) { rotated[i]=bf(rotated[i]);bad|=!isfinite(rotated[i]); }
    } else if (h>=24 && h<26) {
        if constexpr(BITS) {
            projected4(values,p+12800+(h-24)*256+column,true,bad);
            if constexpr(BITS==4) { ks=lie_kv::quant4(rotated,k4,bad);vs=lie_kv::quant4(values,v4,bad); }
            else { ks=lie_kv::quant8(rotated,kc,bad);vs=lie_kv::quant8(values,vc,bad); }
            scale_bad=!isfinite(__half2float(ks)) || !isfinite(__half2float(vs));
        } else {
            // Original BF16 V remains the projected tensor's raw BF16 bits.
            raw_v=lie_bf16_vector::load4(p+12800+(h-24)*256+column);
            bad|=nonfinite4(raw_v);
        }
    }
    unsigned fault=(bad?LIE_ATTN_PREP_NUMERIC:0)|(rotary_bad?LIE_ATTN_PREP_ROTARY:0)|(scale_bad?LIE_ATTN_PREP_SCALE:0);
    __shared__ unsigned errors[2];unsigned mask=__ballot_sync(0xffffffffu,fault!=0);
    unsigned merged=0;for (unsigned step=16;step;step/=2) fault|=__shfl_xor_sync(0xffffffffu,fault,step);
    if (!(t%32)) errors[t/32]=mask?fault:0;__syncthreads();merged=errors[0]|errors[1];
    if (merged) { if (!t) atomicOr(status,merged);return; }
#pragma unroll
    for (unsigned i=0;i<4;++i) {
        unsigned d=t*4+i;
        if (h<24) {
            if constexpr(BITS) ((__nv_bfloat16*)a.q.data)[((size_t)r*24+h)*256+d]=__float2bfloat16_rn(rotated[i]);
            else if(!(i&1u))lie_bf16_vector::store2((bf16*)a.q.data+((size_t)r*24+h)*256+d,rounded[i>>1]);
        }
        else if (h<26) {
            size_t at=((size_t)pos*2+h-24)*256+d;
            if constexpr(BITS==4) {
                if(!(i&1u)) { ((unsigned char*)a.k.data)[at/2]=k4[i/2];((unsigned char*)a.v.data)[at/2]=v4[i/2]; }
            }
            else if constexpr(BITS==8) { ((signed char*)a.k.data)[at]=kc[i];((signed char*)a.v.data)[at]=vc[i]; }
            else if(!(i&1u)) {
                lie_bf16_vector::store2((bf16*)a.k.data+at,rounded[i>>1]);
                lie_bf16_vector::store2((bf16*)a.v.data+at,i<2?raw_v.x:raw_v.y);
            }
        } else if (d<128 && !(i&1u)) {
            // IQ already crossed the original BF16 boundary before this store.
            lie_bf16_vector::store2((bf16*)a.iq.data+((size_t)r*4+h-26)*128+d,rounded[i>>1]);
        }
    }
    if (h>=24 && h<26 && BITS && !(t%8)) { size_t at=((size_t)pos*2+h-24)*8+t/8;((__half*)a.k_scales.data)[at]=ks;((__half*)a.v_scales.data)[at]=vs; }
}
template<unsigned BITS,unsigned MODE,bool GUARDED> __global__ void prep(lie_cuda_attn_prep_args a,const unsigned *guard) {
    if constexpr(GUARDED) { if(*guard) { if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_PREP_UPSTREAM);return; } }
    unsigned p0=*(const unsigned*)a.position.data;
    if(p0>a.context || a.rows>a.context-p0) { if(!threadIdx.x)atomicOr((unsigned*)a.status.data,LIE_ATTN_PREP_POSITION);return; }
    prep_row<BITS,MODE>(a,p0+blockIdx.x);
}
template<unsigned BITS,unsigned MODE> __global__ void prep_multi(lie_cuda_attn_prep_args a,lie_attn_multi_device m,const unsigned *guard) {
    if(guard && *guard) { if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_PREP_UPSTREAM);return; }
    int s=m.sid[blockIdx.x],pos=m.posr[blockIdx.x];
    if(s<0 || (unsigned)s>=m.streams || pos<0 || (unsigned)pos>=a.capacity) {
        if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_PREP_POSITION);return;
    }
    a.k.data=lie_attn_cache(m,s,0);a.v.data=lie_attn_cache(m,s,1);
    a.k_scales.data=lie_attn_cache(m,s,2);a.v_scales.data=lie_attn_cache(m,s,3);a.index_keys.data=lie_attn_cache(m,s,4);
    prep_row<BITS,MODE>(a,(unsigned)pos);
}
template<unsigned BITS,unsigned MODE> __global__ void prep_multi_storage(lie_cuda_attn_prep_args a,lie_attn_multi_device m,const unsigned *capacities,const unsigned *guard) {
    if(guard && *guard) { if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_PREP_UPSTREAM);return; }
    int s=m.sid[blockIdx.x],pos=m.posr[blockIdx.x];
    if(s<0 || (unsigned)s>=m.streams || pos<0 || (unsigned)pos>=capacities[s]) {
        if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_PREP_POSITION);return;
    }
    a.k.data=lie_attn_cache(m,s,0);a.v.data=lie_attn_cache(m,s,1);
    a.k_scales.data=lie_attn_cache(m,s,2);a.v_scales.data=lie_attn_cache(m,s,3);a.index_keys.data=lie_attn_cache(m,s,4);
    prep_row<BITS,MODE>(a,(unsigned)pos);
}
template<unsigned BITS,unsigned MODE> cudaError_t launch_prep(const lie_cuda_attn_prep_args &a,const unsigned *guard,
    lie_attn_multi_device m,const unsigned *capacities,unsigned kind) {
    dim3 grid(a.rows,31);cudaStream_t stream=(cudaStream_t)a.stream;
    if(kind==2)prep_multi_storage<BITS,MODE><<<grid,64,0,stream>>>(a,m,capacities,guard);
    else if(kind==1)prep_multi<BITS,MODE><<<grid,64,0,stream>>>(a,m,guard);
    else if(guard)prep<BITS,MODE,true><<<grid,64,0,stream>>>(a,guard);
    else prep<BITS,MODE,false><<<grid,64,0,stream>>>(a,nullptr);
    return cudaGetLastError();
}
template<unsigned BITS> cudaError_t launch_mode(const lie_cuda_attn_prep_args &a,const unsigned *guard,
    lie_attn_multi_device m,const unsigned *capacities,unsigned kind) {
    if(a.rope_mode==2)return launch_prep<BITS,2>(a,guard,m,capacities,kind);
    if(a.rope_mode==1)return launch_prep<BITS,1>(a,guard,m,capacities,kind);
    return launch_prep<BITS,0>(a,guard,m,capacities,kind);
}
cudaError_t dispatch_prep(const lie_cuda_attn_prep_args &a,const unsigned *guard,
    lie_attn_multi_device m={},const unsigned *capacities=nullptr,unsigned kind=0) {
    if(a.bits==4)return launch_mode<4>(a,guard,m,capacities,kind);
    return a.bits?launch_mode<8>(a,guard,m,capacities,kind):launch_mode<0>(a,guard,m,capacities,kind);
}
}
static lie_status enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_attn_prep_sizes s;lie_status st=guard.data?lie_cuda_attn_prep_guard_validate(a,guard,e):lie_cuda_attn_prep_validate(a,&s,e);if (st!=LIE_OK) return st;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if (r==cudaSuccess)r=dispatch_prep(*a,(const unsigned*)guard.data);
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA attention preparation failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_attn_prep_enqueue(const lie_cuda_attn_prep_args *a,lie_error *e) { return enqueue(a,{},e); }
extern "C" lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_attn_prep_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,g,e):s;
}
// Private composition entry: the whole cohort has already been validated.
extern "C" lie_status lie_cuda_attn_prep_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_cuda_span g,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->prep.status.data,0,4,stream);
    if(r==cudaSuccess)r=dispatch_prep(a->prep,(const unsigned*)g.data,lie_attn_multi_device_view(a),nullptr,1);
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA multi attention preparation: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_attn_prep_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_cuda_span g,lie_error *e) {
    const lie_cuda_attn_multi_args *a=s->args;
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->prep.status.data,0,4,stream);
    if(r==cudaSuccess)r=dispatch_prep(a->prep,(const unsigned*)g.data,lie_attn_multi_device_view(a),
        (const unsigned*)s->device_capacities.data,2);
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA multi storage preparation: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
