// SPDX-License-Identifier: MIT AND Apache-2.0
// Multi-table and constexpr rotary MODE dispatch follow frozen TensorFold
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
// retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Prior MIT body below.
// Translation of TensorFold families/qwen4_exp/cuda/attention.py _pool/_scores
// at 191188075bca56a7c71074a79375eb4c1cb22e1c and MiaAI vision patch 0008
// at c506d4c1498a32be7f8f9bd5555a2105caea9c10.
// Copyright (c) 2026 TensorFold contributors; Copyright (c) 2026 MiaAI-Lab.
// See third_party/TensorFold-LICENSE and third_party/MiaAI-TensorFold-LICENSE.
// C ownership, absolute rotary history and fault guards are LIE's.
// Complete pooling mean/partner/normalization flow follows current _pool_block;
// native vector producers preserve public aligned4 loans. Exact generated
// original/native access widths and math remain deferred acceptance gates.
#include "lie/cuda_qsa_score.h"
#include "bf16_vector.cuh"
#include "attn_multi_tables.cuh"
#include "rope_math.cuh"
#include "triton_f32.cuh"
#if LIE_SPARK_QSA_NATIVE_SCORE
#include "qsa_score_query_fullwarp_api.cuh"
#include "../../src/cuda_qsa_prefill_variants.h"
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float full_div(float x,float y) { return lie_triton_f32::divide(x,y); }
using bf16=__nv_bfloat16;
// Four/eight BF16 channels per existing pool/score lane. The C span contract
// remains aligned4, including borrowed views; no wider caller alignment is
// imposed and no access reaches beyond its validated logical channel extent.
__device__ __forceinline__ uint2 load4(const bf16 *p) {
    if(!((uintptr_t)p&7u))return *(const uint2*)p;
    const unsigned *v=(const unsigned*)p;return make_uint2(v[0],v[1]);
}
__device__ __forceinline__ uint4 load8(const bf16 *p) {
    if(!((uintptr_t)p&15u))return *(const uint4*)p;
    const unsigned *v=(const unsigned*)p;return make_uint4(v[0],v[1],v[2],v[3]);
}
__device__ __forceinline__ float component(uint2 v,unsigned i) {
    unsigned word=i<2?v.x:v.y;
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)(word>>((i&1u)*16))));
}
__device__ __forceinline__ unsigned short component_bits(uint4 v,unsigned i) {
    unsigned word=i<2?v.x:i<4?v.y:i<6?v.z:v.w;
    return (unsigned short)(word>>((i&1u)*16));
}
__device__ __forceinline__ bool finite_bits(unsigned short bits) {
    return (bits&0x7f80u)!=0x7f80u;
}
__device__ __forceinline__ float score_fma(unsigned short key,unsigned short query,float sum) {
#if __CUDA_ARCH__ >= 800
    float out;
    asm volatile("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(out) : "h"(key),"h"(query),"f"(sum));
    return out;
#else
    return __fmaf_rn(__bfloat162float(__ushort_as_bfloat16(key)),
                    __bfloat162float(__ushort_as_bfloat16(query)),sum);
#endif
}
__device__ __forceinline__ void pool_mean(float (&x)[4],const bf16 *keys,
        unsigned first,unsigned column,bool &bad) {
    uint2 inputs[4];
#pragma unroll
    for(unsigned k=0;k<4;++k)inputs[k]=load4(keys+(size_t)(first+k)*128+column);
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        float sum=component(inputs[0],i);bad|=!isfinite(sum);
#pragma unroll
        for(unsigned k=1;k<4;++k) {
            float v=component(inputs[k],i);bad|=!isfinite(v);sum=__fadd_rn(sum,v);
        }
        x[i]=bf(full_div(sum,4.0f));bad|=!isfinite(x[i]);
    }
}
__device__ __forceinline__ void pool_norm(float (&n)[4],float (&x)[4],
        const float *scale,unsigned column,float inv,bool &bad) {
#pragma unroll
    for(unsigned pair=0;pair<2;++pair) {
        unsigned i=2*pair;
        float w0=scale[column+i],w1=scale[column+i+1];
        bad|=!isfinite(w0) || !isfinite(w1);
        unsigned bits=lie_bf16_vector::scale_round_pair(x[i],x[i+1],inv,w0,w1);
        n[i]=__bfloat162float(lie_bf16_vector::element(bits,0));
        n[i+1]=__bfloat162float(lie_bf16_vector::element(bits,1));
        bad|=!isfinite(n[i]) || !isfinite(n[i+1]);
    }
}
__device__ __forceinline__ void store4(bf16 *p,unsigned first,unsigned second) {
    const uint2 packed=make_uint2(first,second);
    if(!((uintptr_t)p&7u))*(uint2*)p=packed;
    else {unsigned *words=(unsigned*)p;words[0]=packed.x;words[1]=packed.y;}
}
template<unsigned MODE>
__device__ __forceinline__ void pool_block(lie_cuda_qsa_score_args a,unsigned p0,unsigned i,const unsigned *upstream) {
    static_assert(MODE<=2);
    unsigned lane=threadIdx.x;
    unsigned *status=(unsigned*)a.pool_status.data;
    if (upstream && *upstream) { if (!lane) atomicOr(status,LIE_QSA_POOL_UPSTREAM);return; }
    if (p0>a.context || a.rows>a.context-p0) { if (!lane) atomicOr(status,LIE_QSA_POOL_POSITION);return; }
    unsigned b=p0/4+i,first=b*4;if (first+4>p0+a.rows) return;
    unsigned column=lane*4;
    float x[4],n[4];bool bad=false;const bf16 *keys=(const bf16*)a.keys.data;
    pool_mean(x,keys,first,column,bad);
    float ss=__fmaf_rn(x[3],x[3],__fmaf_rn(x[2],x[2],__fmaf_rn(x[0],x[0],__fmul_rn(x[1],x[1]))));
    for (unsigned step=16;step;step/=2) ss=__fadd_rn(ss,__shfl_xor_sync(0xffffffffu,ss,step));
    float inv=lie_triton_f32::inverse_rms_fma(ss,1.f/128.f,a.epsilon);bad|=!isfinite(ss) || !isfinite(inv);
    pool_norm(n,x,(const float*)a.scale.data,column,inv,bad);
    // Original _pool_block rereads the partner's four cache rows, averages
    // them and applies the same rinv plus its own weights/BF16 boundary. Do
    // not substitute a shuffle of the already normalized local channel.
    unsigned partner=column<32?column+32:column<64?column-32:column;
    float xp[4],xpn[4];pool_mean(xp,keys,first,partner,bad);
    pool_norm(xpn,xp,(const float*)a.scale.data,partner,inv,bad);
    long long positions[3]={(long long)first,(long long)first,(long long)first};
    if constexpr(MODE==LIE_QSA_ROPE_OFFSET) {
        long long p=(long long)first+*(const int*)a.delta.data;positions[0]=positions[1]=positions[2]=p;
    } else if constexpr(MODE==LIE_QSA_ROPE_AXES) {
        for (unsigned i=0;i<3;++i) positions[i]=((const int*)a.rope.data)[(size_t)first*3+i];
    }
    bool rotary_bad=false;for (unsigned i=0;i<3;++i) rotary_bad|=positions[i]<0 || positions[i]>16777215;
    float out[4];
#pragma unroll
    for (unsigned pair=0;pair<2;++pair) {
        unsigned d=column+2*pair;
        if (d<64) {
            long long selected[2];float frequency[2];
#pragma unroll
            for(unsigned lane=0;lane<2;++lane) {
                unsigned j=(d+lane)%32;selected[lane]=positions[0];
                if constexpr(MODE==LIE_QSA_ROPE_AXES) {
                    unsigned axis=j%3==1 && j<3*a.section_h?1:j%3==2 && j<3*a.section_w?2:0;
                    selected[lane]=positions[axis];
                }
                frequency[lane]=((const float*)a.inv_freq.data)[j];bad|=!isfinite(frequency[lane]);
            }
            lie_rope::rotate_pair(n+2*pair,xpn+2*pair,selected,frequency,d>=32,out+2*pair);
        } else {
            out[2*pair]=n[2*pair];out[2*pair+1]=n[2*pair+1];
        }
    }
    unsigned rounded[2];
#pragma unroll
    for (unsigned pair=0;pair<2;++pair) {
        rounded[pair]=lie_bf16_vector::pack_pair(out[2*pair],out[2*pair+1]);
        // A BF16 value is finite exactly when its exponent is not all ones.
        // Inspect the published words without converting or rounding them again.
        bad|=!finite_bits((unsigned short)rounded[pair]) ||
             !finite_bits((unsigned short)(rounded[pair]>>16));
    }
    unsigned fault=__any_sync(0xffffffffu,bad)?LIE_QSA_POOL_NUMERIC:0;
    if (rotary_bad) fault|=LIE_QSA_POOL_ROTARY;
    if (fault) { if (!lane) atomicOr(status,fault);return; }
    store4((bf16*)a.pooled.data+(size_t)b*128+column,rounded[0],rounded[1]);
}
template<unsigned MODE> __global__ void pool(lie_cuda_qsa_score_args a,const unsigned *upstream) {
    pool_block<MODE>(a,*(const unsigned*)a.position.data,blockIdx.x,upstream);
}
template<unsigned MODE> __global__ void pool_multi(lie_cuda_qsa_score_args a,lie_attn_multi_device m,const unsigned *upstream) {
    unsigned s=blockIdx.x;a.pool_status.data=(unsigned*)a.pool_status.data+s;
    // Prep faults suppress table/cache reads, including unsafe candidates.
    if(*upstream) { if(!threadIdx.x)atomicOr((unsigned*)a.pool_status.data,(unsigned)LIE_QSA_POOL_UPSTREAM);return; }
    int first=m.first[s],count=m.counts[s];
    if(first<0 || count<=0 || (unsigned)first>a.capacity || (unsigned)count>a.capacity-(unsigned)first) {
        if(!threadIdx.x)atomicOr((unsigned*)a.pool_status.data,(unsigned)LIE_QSA_POOL_POSITION);return;
    }
    a.rows=(unsigned)count;a.context=(unsigned)first+(unsigned)count;
    a.keys.data=lie_attn_cache(m,s,4);a.pooled.data=lie_attn_cache(m,s,5);
    pool_block<MODE>(a,(unsigned)first,blockIdx.y,nullptr);
}
template<unsigned MODE> __global__ void pool_multi_storage(lie_cuda_qsa_score_args a,lie_attn_multi_device m,const unsigned *capacities,const unsigned *upstream) {
    unsigned s=blockIdx.x;a.pool_status.data=(unsigned*)a.pool_status.data+s;
    if(*upstream) { if(!threadIdx.x)atomicOr((unsigned*)a.pool_status.data,(unsigned)LIE_QSA_POOL_UPSTREAM);return; }
    int first=m.first[s],count=m.counts[s];unsigned capacity=capacities[s];
    if(first<0 || count<=0 || (unsigned)first>capacity || (unsigned)count>capacity-(unsigned)first) {
        if(!threadIdx.x)atomicOr((unsigned*)a.pool_status.data,(unsigned)LIE_QSA_POOL_POSITION);return;
    }
    a.rows=(unsigned)count;a.context=(unsigned)first+(unsigned)count;
    a.keys.data=lie_attn_cache(m,s,4);a.pooled.data=lie_attn_cache(m,s,5);
    pool_block<MODE>(a,(unsigned)first,blockIdx.y,nullptr);
}
template<unsigned MODE> cudaError_t launch_pool(const lie_cuda_qsa_score_args &a,const unsigned *upstream,
    lie_attn_multi_device m,const unsigned *capacities,unsigned kind,unsigned most) {
    cudaStream_t stream=(cudaStream_t)a.stream;
    if(kind==2)pool_multi_storage<MODE><<<dim3(m.streams,most/4+2),32,0,stream>>>(a,m,capacities,upstream);
    else if(kind==1)pool_multi<MODE><<<dim3(m.streams,most/4+2),32,0,stream>>>(a,m,upstream);
    else pool<MODE><<<a.rows/4+2,32,0,stream>>>(a,upstream);
    return cudaGetLastError();
}
cudaError_t dispatch_pool(const lie_cuda_qsa_score_args &a,const unsigned *upstream,
    lie_attn_multi_device m={},const unsigned *capacities=nullptr,unsigned kind=0,unsigned most=0) {
    if(a.rope_mode==LIE_QSA_ROPE_AXES)return launch_pool<2>(a,upstream,m,capacities,kind,most);
    if(a.rope_mode==LIE_QSA_ROPE_OFFSET)return launch_pool<1>(a,upstream,m,capacities,kind,most);
    return launch_pool<0>(a,upstream,m,capacities,kind,most);
}
__global__ void scores(lie_cuda_qsa_score_args a,unsigned stride,const unsigned *upstream) {
    unsigned row=blockIdx.x,p0=*(const unsigned*)a.position.data;
    if(upstream && *upstream) {
        if(!threadIdx.x && !blockIdx.y) atomicOr((unsigned*)a.row_status.data+row,LIE_QSA_POOL_UPSTREAM);
        return;
    }
    if (*(const unsigned*)a.pool_status.data) return;
    if(p0>a.context || a.rows>a.context-p0) {
        if(!threadIdx.x && !blockIdx.y) atomicOr((unsigned*)a.row_status.data+row,LIE_QSA_POOL_POSITION);
        return;
    }
    unsigned complete=(p0+row+1)/4;
    if (complete<=a.budget/4) return;
    // Original _scores BB=64, sizePerThread=[1,8], threadsPerWarp=[2,16],
    // warpsPerCTA=[4,1]: eight rows per half-warp register group. Preserve
    // its query reuse and per-score FMA/head/reduction order.
    unsigned t=threadIdx.x,b=blockIdx.y*64+t/16,lane=t%16;
    if (blockIdx.y*64>=complete) return;
    unsigned mask=(t%32<16)?0x0000ffffu:0xffff0000u;
    unsigned short key[8][8];float total[8]={0};bool bad[8]={false};
#pragma unroll
    for (unsigned r=0;r<8;++r) {
        unsigned block=b+r*8;
        uint4 input=block<complete?load8((const bf16*)a.pooled.data+(size_t)block*128+lane*8):make_uint4(0,0,0,0);
#pragma unroll
        for (unsigned i=0;i<8;++i) {
            key[r][i]=component_bits(input,i);
            bad[r]|=!finite_bits(key[r][i]);
        }
    }
#pragma unroll
    for (unsigned h=0;h<4;++h) {
        uint4 input=load8((const bf16*)a.queries.data+((size_t)row*4+h)*128+lane*8);
        unsigned short query[8];bool query_bad=false;
#pragma unroll
        for (unsigned i=0;i<8;++i) { query[i]=component_bits(input,i);query_bad|=!finite_bits(query[i]); }
#pragma unroll
        for (unsigned r=0;r<8;++r) {
            // Retained historical TensorFold _scores PTX starts with channel 1's FP32
            // multiply, then contracts BF16 channels 0 and 2..7 into FP32.
            float dot=__fmul_rn(__bfloat162float(__ushort_as_bfloat16(key[r][1])),
                                __bfloat162float(__ushort_as_bfloat16(query[1])));
            dot=score_fma(key[r][0],query[0],dot);bad[r]|=query_bad;
#pragma unroll
            for (unsigned i=2;i<8;++i) dot=score_fma(key[r][i],query[i],dot);
            for (unsigned d=8;d;d/=2) dot=__fadd_rn(dot,__shfl_xor_sync(mask,dot,d,16));
            bad[r]|=!isfinite(dot);total[r]=__fadd_rn(total[r],fmaxf(dot,0.0f));
        }
    }
#pragma unroll
    for (unsigned r=0;r<8;++r) {
        float result=full_div(total[r],11.31370830535888671875f);bad[r]|=!isfinite(result);
        bool invalid=__any_sync(mask,bad[r]);
        if (!lane && b+r*8<complete) {
            if (invalid) atomicOr((unsigned*)a.row_status.data+row,LIE_QSA_DOT_NUMERIC);
            else ((float*)a.scores.data)[(size_t)row*stride+b+r*8]=result;
        }
    }
}
}
enum { COMBINED=0, POOL_ONLY=1, ROWS_ONLY=2 };
static lie_status enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,
    const unsigned *upstream,unsigned stage,lie_error *e,[[maybe_unused]] unsigned query_width=0u) {
    lie_cuda_qsa_score_sizes s;lie_status st=stage==POOL_ONLY?lie_cuda_qsa_pool_storage_validate(a,cache_capacity,&s,e):lie_cuda_qsa_score_storage_validate(a,cache_capacity,&s,e);if (st!=LIE_OK) return st;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t r=cudaSuccess;
    if(stage!=ROWS_ONLY)r=cudaMemsetAsync(a->pool_status.data,0,s.pool_status,stream);
    if (r==cudaSuccess && stage!=POOL_ONLY) r=cudaMemsetAsync(a->row_status.data,0,s.row_status,stream);
    if (r==cudaSuccess && stage!=ROWS_ONLY)r=dispatch_pool(*a,upstream);
    if(r==cudaSuccess&&stage!=POOL_ONLY) {
        const unsigned columns=(s.launch_blocks+63u)/64u;
        const unsigned *guard=stage==ROWS_ONLY?upstream:nullptr;
#if LIE_SPARK_QSA_NATIVE_SCORE
        if(query_width)r=lie_cuda_qsa_query_fullwarp_force_score(a,s.blocks,columns,guard,query_width);
        else
#endif
        {
            scores<<<dim3(a->rows,columns),128,0,stream>>>(*a,s.blocks,guard);
            r=cudaGetLastError();
        }
    }
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA QSA scoring failed: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_qsa_score_enqueue(const lie_cuda_qsa_score_args *a,lie_error *e) { return enqueue(a,a?a->capacity:0,nullptr,COMBINED,e); }
extern "C" lie_status lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_guard_validate(a,upstream,e);if (st!=LIE_OK) return st;
    return enqueue(a,a->capacity,(const unsigned*)upstream.data,COMBINED,e);
}
extern "C" lie_status lie_cuda_qsa_pool_enqueue(const lie_cuda_qsa_score_args *a,lie_error *e) { return enqueue(a,a?a->capacity:0,nullptr,POOL_ONLY,e); }
extern "C" lie_status lie_cuda_qsa_pool_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_pool_guard_validate(a,upstream,e);if(st!=LIE_OK)return st;
    return enqueue(a,a->capacity,(const unsigned*)upstream.data,POOL_ONLY,e);
}
extern "C" lie_status lie_cuda_qsa_rows_enqueue(const lie_cuda_qsa_score_args *a,lie_error *e) { return enqueue(a,a?a->capacity:0,nullptr,ROWS_ONLY,e); }
extern "C" lie_status lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_guard_validate(a,upstream,e);if(st!=LIE_OK)return st;
    return enqueue(a,a->capacity,(const unsigned*)upstream.data,ROWS_ONLY,e);
}
extern "C" lie_status lie_cuda_qsa_score_storage_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_error *e) {
    return enqueue(a,cache_capacity,nullptr,COMBINED,e);
}
extern "C" lie_status lie_cuda_qsa_score_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_storage_guard_validate(a,cache_capacity,upstream,e);if(st!=LIE_OK)return st;
    return enqueue(a,cache_capacity,(const unsigned*)upstream.data,COMBINED,e);
}
extern "C" lie_status lie_cuda_qsa_pool_storage_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_error *e) {
    return enqueue(a,cache_capacity,nullptr,POOL_ONLY,e);
}
extern "C" lie_status lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_pool_storage_guard_validate(a,cache_capacity,upstream,e);if(st!=LIE_OK)return st;
    return enqueue(a,cache_capacity,(const unsigned*)upstream.data,POOL_ONLY,e);
}
extern "C" lie_status lie_cuda_qsa_rows_storage_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_error *e) {
    return enqueue(a,cache_capacity,nullptr,ROWS_ONLY,e);
}
extern "C" lie_status lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,unsigned cache_capacity,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_storage_guard_validate(a,cache_capacity,upstream,e);if(st!=LIE_OK)return st;
    return enqueue(a,cache_capacity,(const unsigned*)upstream.data,ROWS_ONLY,e);
}
#if LIE_SPARK_QSA_NATIVE_SCORE
extern "C" lie_status lie_cuda_qsa_fullwarp_rows_enqueue(const lie_cuda_qsa_score_args *a,
    uint32_t cache_capacity,lie_cuda_span upstream,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_storage_guard_validate(a,cache_capacity,upstream,e);
    if(st!=LIE_OK)return st;
    const unsigned width=lie_cuda_qsa_fullwarp_width(a->rows,a->context,a->budget);
    return enqueue(a,cache_capacity,(const unsigned*)upstream.data,ROWS_ONLY,e,width);
}
#endif
// Private composition entry: admitted sealed tables and all loans stay alive.
extern "C" lie_status lie_cuda_qsa_pool_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->prep.stream;
    cudaError_t r=cudaMemsetAsync(a->index.pool_status.data,0,(size_t)a->tables.streams*4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->index.row_status.data,0,(size_t)a->prep.rows*4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->selection.status.data,0,(size_t)a->prep.rows*4,stream);
    unsigned most=0;const lie_row_tables_segment *v=(const lie_row_tables_segment*)a->tables.segments.data;
    for(unsigned s=0;s<a->tables.streams;++s)if(v[s].rows>most)most=v[s].rows;
    if(r==cudaSuccess && a->prep.capacity>2048)r=dispatch_pool(a->index,(const unsigned*)a->prep.status.data,
        lie_attn_multi_device_view(a),nullptr,1,most);
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA multi QSA pooling: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_qsa_pool_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_error *e) {
    const lie_cuda_attn_multi_args *a=s->args;
    cudaStream_t stream=(cudaStream_t)a->prep.stream;
    cudaError_t r=cudaMemsetAsync(a->index.pool_status.data,0,(size_t)a->tables.streams*4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->index.row_status.data,0,(size_t)a->prep.rows*4,stream);
    if(r==cudaSuccess)r=cudaMemsetAsync(a->selection.status.data,0,(size_t)a->prep.rows*4,stream);
    unsigned most=0;const lie_row_tables_segment *v=(const lie_row_tables_segment*)a->tables.segments.data;
    for(unsigned i=0;i<a->tables.streams;++i)if(v[i].rows>most)most=v[i].rows;
    if(r==cudaSuccess && a->prep.capacity>2048)r=dispatch_pool(a->index,(const unsigned*)a->prep.status.data,
        lie_attn_multi_device_view(a),(const unsigned*)s->device_capacities.data,2,most);
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA multi storage QSA pooling: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
