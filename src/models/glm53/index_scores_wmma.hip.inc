/* SPDX-License-Identifier: MIT */
/* Original-format Flash DSA index-score experiment. Kyojin's indexer uses a
 * query/key GEMM tile. This first-party gfx1151 port uses WMMA 16x16x16 while
 * retaining original F32 head weights and F32 score output. The original F32
 * query is represented as two F16 terms, with the F16 pooled key unchanged.
 * Changed dot association remains a numerical qualification requirement. */
#include <hip/hip_fp16.h>
#include <cfloat>
using index_v16h = _Float16 __attribute__((ext_vector_type(16)));
using index_v8f = float __attribute__((ext_vector_type(8)));

__global__ static void index_pack_query_halves(const float *q,__half *packed,
    size_t count) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float v=q[i];
    __half high=__float2half_rn(v);
    packed[i]=high;
    packed[count+i]=__float2half_rn(v-__half2float(high));
}

[[maybe_unused]] __launch_bounds__(32) __global__ static void index_scores_wmma16(
    float *scores,const __half *pool,const __half *query,const float *weights,
    unsigned position,unsigned score_stride,unsigned tokens) {
    unsigned lane=threadIdx.x,sub=lane&15,half=lane>>4;
    unsigned t0=blockIdx.y*16,row0=blockIdx.x*16;
    unsigned max_t=t0+15<tokens?t0+15:tokens-1;
    if(position+max_t+1<=2048 || row0>=(position+max_t+1)/4)return;
    const size_t query_count=(size_t)tokens*4096;
    index_v16h key[8];
#pragma unroll
    for(unsigned d=0;d<8;++d) {
        unsigned row=row0+sub;
        key[d]=index_v16h{};
        if(row<(position+tokens)/4)
            __builtin_memcpy(&key[d],pool+(size_t)row*128+d*16,sizeof(index_v16h));
    }
    float score[8]={};
#pragma clang loop unroll(disable)
    for(unsigned h=0;h<32;++h) {
        index_v8f high={},low={};
#pragma unroll
        for(unsigned d=0;d<8;++d) {
            index_v16h qhi={},qlo={};
            unsigned t=t0+sub;
            if(t<tokens) {
                size_t at=(size_t)t*4096+h*128+d*16;
                __builtin_memcpy(&qhi,query+at,sizeof(index_v16h));
                __builtin_memcpy(&qlo,query+query_count+at,sizeof(index_v16h));
            }
            high=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qhi,key[d],high);
            low=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qlo,key[d],low);
        }
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            unsigned t=t0+2*i+half;
            if(t<tokens) {
                float dot=high[i]+low[i];
                score[i]+=fmaxf(dot/64.0f,0.0f)*weights[(size_t)t*32+h];
            }
        }
    }
#pragma unroll
    for(unsigned i=0;i<8;++i) {
        unsigned t=t0+2*i+half,row=row0+sub;
        if(t<tokens && row<(position+t+1)/4 && position+t+1>2048)
            scores[(size_t)t*score_stride+row]=score[i];
    }
}

#if LIE_GLM53_INDEX_WMMA_M64N128
/* Kyojin groups a 64-query by 128-key score tile. Keep LIE's original
 * F32-to-two-F16 query split, F16 pooled keys, F32 head weights and F32 score
 * stores. Eight warps own disjoint 16-key stripes; each stripe retains its
 * key fragments while it visits four 16-query subtiles. This reduces key
 * fragment reloads and CTA count without adopting Kyojin's F16 score/top-k
 * contract or removing LIE's exact F32 refinement. */
__launch_bounds__(256) __global__ static void index_scores_wmma64x128(
    float *scores,const __half *pool,const __half *query,const float *weights,
    unsigned position,unsigned score_stride,unsigned tokens) {
    const unsigned lane=threadIdx.x&31U;
    const unsigned sub=lane&15U;
    const unsigned half=lane>>4U;
    const unsigned wave=threadIdx.x>>5U;
    const unsigned query_base=blockIdx.y*64U;
    const unsigned key_base=blockIdx.x*128U+wave*16U;
    const unsigned max_t=query_base+63U<tokens?query_base+63U:tokens-1U;
    if(position+max_t+1U<=2048U || key_base>=(position+max_t+1U)/4U)return;
    const size_t query_count=(size_t)tokens*4096U;
    index_v16h key[8];
#pragma unroll
    for(unsigned d=0;d<8;++d) {
        const unsigned row=key_base+sub;
        key[d]=index_v16h{};
        if(row<(position+tokens)/4U)
            __builtin_memcpy(&key[d],pool+(size_t)row*128U+d*16U,sizeof(index_v16h));
    }
#pragma unroll
    for(unsigned m=0;m<4;++m) {
        const unsigned t0=query_base+m*16U;
        float score[8]={};
#pragma clang loop unroll(disable)
        for(unsigned h=0;h<32;++h) {
            index_v8f high={},low={};
#pragma unroll
            for(unsigned d=0;d<8;++d) {
                index_v16h qhi={},qlo={};
                const unsigned t=t0+sub;
                if(t<tokens) {
                    const size_t at=(size_t)t*4096U+h*128U+d*16U;
                    __builtin_memcpy(&qhi,query+at,sizeof(index_v16h));
                    __builtin_memcpy(&qlo,query+query_count+at,sizeof(index_v16h));
                }
                high=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qhi,key[d],high);
                low=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qlo,key[d],low);
            }
#pragma unroll
            for(unsigned i=0;i<8;++i) {
                const unsigned t=t0+2U*i+half;
                if(t<tokens) {
                    const float dot=high[i]+low[i];
                    score[i]+=fmaxf(dot/64.0f,0.0f)*weights[(size_t)t*32U+h];
                }
            }
        }
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned t=t0+2U*i+half,row=key_base+sub;
            if(t<tokens && row<(position+t+1U)/4U && position+t+1U>2048U)
                scores[(size_t)t*score_stride+row]=score[i];
        }
    }
}
#endif

/* The preview selector does not change scores. Snapshot its rank-512 score
 * before any exact scorer writes the score matrix. A non-finite preview uses
 * -Inf to request exact rescoring of every visible pool. */
#if !LIE_GLM53_INDEX_WMMA_BOUND
[[maybe_unused]] __global__ static void index_refine_threshold(float *threshold,
    const float *scores,const int32_t *selected,unsigned position,
    unsigned score_stride) {
    unsigned t=blockIdx.x;
    if(position+t+1<=2048)return;
    int32_t selected_pool=selected[(size_t)t*2051+511*4];
    threshold[t]=selected_pool<0?-INFINITY:
        scores[(size_t)t*score_stride+(unsigned)selected_pool/4];
}
#endif

#if LIE_GLM53_INDEX_WMMA_BOUND
/* Maximum pooled-key magnitude for the visible chunk. One launch per DSA
 * layer is cheaper than scanning all keys for every query. A non-finite key
 * forces the exact scorer instead of trusting approximate matrix scores. */
[[maybe_unused]] __launch_bounds__(256) __global__ static void index_refine_key_max(
    float *out,const __half *pool,unsigned rows) {
    unsigned lane=threadIdx.x;
    float maximum=0;
    for(size_t i=lane;i<(size_t)rows*128;i+=256) {
        float x=__half2float(pool[i]);
        maximum=isfinite(x)?fmaxf(maximum,fabsf(x)):INFINITY;
    }
    __shared__ float partial[256];partial[lane]=maximum;
    __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(lane<step)partial[lane]=fmaxf(partial[lane],partial[lane+step]);
        __syncthreads();
    }
    if(!lane)out[0]=partial[0];
}

#if LIE_GLM53_INDEX_KEYMAX_PARALLEL
/* An exact maximum of nonnegative F32 values: F16 converts exactly, absf
 * makes either zero positive, and every nonfinite operand becomes +Inf.
 * The block/merge order therefore cannot change the returned value. */
[[maybe_unused]] __launch_bounds__(256) __global__ static void index_refine_key_max_parts(
    float *parts,const __half *pool,unsigned rows) {
    unsigned lane=threadIdx.x;
    float maximum=0;
    for(size_t i=(size_t)blockIdx.x*256+lane;i<(size_t)rows*128;
        i+=(size_t)gridDim.x*256) {
        float x=__half2float(pool[i]);
        maximum=isfinite(x)?fmaxf(maximum,fabsf(x)):INFINITY;
    }
    __shared__ float partial[256];partial[lane]=maximum;
    __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(lane<step)partial[lane]=fmaxf(partial[lane],partial[lane+step]);
        __syncthreads();
    }
    if(!lane)parts[blockIdx.x]=partial[0];
}

[[maybe_unused]] __launch_bounds__(256) __global__ static void index_refine_key_max_merge(
    float *out,const float *parts,unsigned count) {
    unsigned lane=threadIdx.x;
    float maximum=0;
    for(unsigned i=lane;i<count;i+=256)maximum=fmaxf(maximum,parts[i]);
    __shared__ float partial[256];partial[lane]=maximum;
    __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(lane<step)partial[lane]=fmaxf(partial[lane],partial[lane+step]);
        __syncthreads();
    }
    if(!lane)out[0]=partial[0];
}
#endif

/* If every approximate score differs from the original by at most E, an
 * approximate loser below rank512-2E cannot enter the original top512.
 * The coefficient exceeds a γ256 F32 product/sum bound plus the F16 high/low
 * representation residue for finite normal operands. This still needs device
 * validation of the gfx1151 WMMA accumulation contract before qualification. */
[[maybe_unused]] __launch_bounds__(256) __global__ static void index_refine_threshold_bound(
    float *threshold,const float *scores,const int32_t *selected,
    const float *query,const float *weights,const float *key_max,
    unsigned position,unsigned score_stride) {
    unsigned t=blockIdx.x,lane=threadIdx.x;
    if(position+t+1<=2048)return;
    float qmax=0;
    for(unsigned i=lane;i<4096;i+=256) {
        float x=query[(size_t)t*4096+i];
        qmax=isfinite(x)?fmaxf(qmax,fabsf(x)):INFINITY;
    }
    __shared__ float partial[256];partial[lane]=qmax;
    __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(lane<step)partial[lane]=fmaxf(partial[lane],partial[lane+step]);
        __syncthreads();
    }
    if(lane)return;
    int32_t selected_pool=selected[(size_t)t*2051+511*4];
    float rank=selected_pool<0?-INFINITY:
        scores[(size_t)t*score_stride+(unsigned)selected_pool/4];
    float kmax=key_max[0];
    double wsum=0;
    for(unsigned h=0;h<32;++h)wsum+=fabs((double)weights[(size_t)t*32+h]);
    if(!isfinite(rank)||!isfinite(partial[0])||partial[0]>65500.0f||
       !isfinite(kmax)||!isfinite(wsum)) {
        threshold[t]=-INFINITY;return;
    }
    double error=2.0e-4*(double(partial[0])+0.002)*double(kmax)*wsum+1.0e-6;
    double cut=(double)rank-2.0*error;
    threshold[t]=cut<-FLT_MAX?-INFINITY:nextafterf((float)cut,-INFINITY);
}
#endif

/* Eight independent original-order score reductions per CTA. The loose
 * threshold includes the approximate winners and nearby losers, then uses
 * exactly the scalar prefill's F32 product/tree/head accumulation order. */
#if LIE_GLM53_INDEX_REFINE_DPP
template<unsigned shift> __device__ __forceinline__ float index_refine_row_shl(float value) {
    static_assert(shift==1 || shift==2 || shift==4 || shift==8);
    /* DPP row_shl reads lane+shift inside its 16-lane row. Only lane zero
     * writes the result; every source lane it needs stays in the first row
     * after the cross-row offset-16 shuffle. */
    int bits=__builtin_bit_cast(int,value);
    return __builtin_bit_cast(float,
        __builtin_amdgcn_mov_dpp(bits,0x100+shift,0xf,0xf,true));
}
#endif
[[maybe_unused]] __launch_bounds__(256) __global__ static void index_refine_scores(
    float *scores,const __half *pool,const float *query,const float *weights,
    const float *threshold,unsigned position,unsigned score_stride) {
    unsigned t=blockIdx.y,visible=position+t+1;
    if(visible<=2048)return;
    unsigned wave=threadIdx.x>>5,lane=threadIdx.x&31;
#if LIE_GLM53_INDEX_WMMA_BOUND
    const float cut=threshold[t];
#else
    const float cut=threshold[t]-1.0e-4f;
#endif
    const float *q=query+(size_t)t*4096,*w=weights+(size_t)t*32;
    float *out=scores+(size_t)t*score_stride;
    for(unsigned row=blockIdx.x*8+wave;row<visible/4;row+=gridDim.x*8) {
        float approx=out[row];
        if(approx<cut && isfinite(approx))continue;
        const __half *key=pool+(size_t)row*128;
        float score=0;
        for(unsigned h=0;h<32;++h) {
            float dot;
            {
#pragma clang fp contract(off)
                float p0=q[h*128+lane]*__half2float(key[lane]);
                float p64=q[h*128+lane+64]*__half2float(key[lane+64]);
                float p32=q[h*128+lane+32]*__half2float(key[lane+32]);
                float p96=q[h*128+lane+96]*__half2float(key[lane+96]);
                dot=(p0+p64)+(p32+p96);
            }
#if LIE_GLM53_INDEX_REFINE_DPP
            dot+=__shfl_down(dot,16,32);
            dot+=index_refine_row_shl<8>(dot);
            dot+=index_refine_row_shl<4>(dot);
            dot+=index_refine_row_shl<2>(dot);
            dot+=index_refine_row_shl<1>(dot);
#else
            for(unsigned offset=16;offset;offset>>=1)
                dot+=__shfl_down(dot,offset,32);
#endif
            if(!lane)score+=fmaxf(dot/64,0)*w[h];
        }
        if(!lane)out[row]=score;
    }
}
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
/* Diagnostic-only second scan of the untouched approximate scores. The
 * refinement overwrites passing cells, so this must precede that launch.
 * Each query owns one output cell; no atomics or model-state writes. */
__launch_bounds__(256) __global__ static void index_count_candidates(
    unsigned *counts,const float *scores,const float *threshold,
    unsigned position,unsigned score_stride) {
    unsigned t=blockIdx.x,visible=position+t+1;
    if(visible<=2048) {
        if(!threadIdx.x)counts[t]=0;
        return;
    }
    unsigned row_count=visible/4;
    float cut=threshold[t];
    const float *row=scores+(size_t)t*score_stride;
    unsigned sum=0;
    for(unsigned i=threadIdx.x;i<row_count;i+=blockDim.x) {
        float approx=row[i];
        sum+=!(approx<cut && isfinite(approx));
    }
    __shared__ unsigned partial[256];
    partial[threadIdx.x]=sum;
    __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(threadIdx.x<step)partial[threadIdx.x]+=partial[threadIdx.x+step];
        __syncthreads();
    }
    /* At most 262144 pooled rows fit in the supported 1M context. Preserve
     * the count in the low bits and mark the all-rescore -Inf threshold. */
    if(!threadIdx.x)counts[t]=partial[0] | (cut==-INFINITY?0x80000000u:0u);
}
#endif
