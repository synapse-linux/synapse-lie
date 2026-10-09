/* SPDX-License-Identifier: MIT */
/* Original-format Flash DSA index-score experiment. Kyojin's indexer uses a
 * query/key GEMM tile. This first-party gfx1151 port uses WMMA 16x16x16 while
 * retaining original F32 head weights and F32 score output. The original F32
 * query is represented as two F16 terms, with the F16 pooled key unchanged.
 * Changed dot association remains a numerical qualification requirement. */
#include <hip/hip_fp16.h>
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

__launch_bounds__(32) __global__ static void index_scores_wmma16(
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
