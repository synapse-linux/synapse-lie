/* SPDX-License-Identifier: MIT */
/* Flash sparse prefill composition using the pinned owned Qwen WMMA fragment
 * and load bodies. Two-pass QK/statistics then PV follows the Kyojin source
 * review, with LIE token-major state, causal IDs, F32 output and C17 scratch.
 * No Qwen/Gufo/Kyojin executor, allocator or model state is imported. */
#include "latent_prefill_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
namespace glm53_qwen_latent {
#include "f16-fragments.inc"
#include "f16-load.inc"
#if LIE_GLM53_PV_HEAD64
static constexpr unsigned kPvHeads=64,kPvThreads=LIE_GLM53_PV_4WAVE_SPLIT4?128:512;
#else
static constexpr unsigned kPvHeads=32,kPvThreads=256;
#endif
static constexpr unsigned kPvWaves=kPvThreads/32;
static constexpr unsigned kPvHeadBlocks=kPvHeads/16;
static constexpr unsigned kPvOutputSplits=LIE_GLM53_PV_4WAVE_SPLIT4?4:(LIE_GLM53_PV_OSPLIT2?2:1);
static constexpr unsigned kPvOutputWidth=512/kPvOutputSplits;
static constexpr unsigned kPvDimTiles=kPvOutputWidth/(kPvWaves*16);
static constexpr unsigned kPvLdsBanks=LIE_GLM53_PV_LDS_DOUBLE?2:1;
static_assert(kPvOutputWidth%(kPvWaves*16)==0);
static_assert(kPvHeadBlocks*kPvDimTiles==(LIE_GLM53_PV_4WAVE_SPLIT4?8:8/kPvOutputSplits));

/* QK reuses each query across all 64-key blocks. Match the original scaled
 * F32-to-F16 rounding once per slice, before the key loop. */
__global__ void narrow_scaled_query(const float *query,__half *narrowed,size_t count) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)narrowed[i]=__float2half_rn(query[i]*0.0625f);
}

#if LIE_GLM53_PV_PRECOMPUTE_PROBS
/* The two PV output-split CTAs use identical selected-key probabilities.
 * Produce the same rounded half2 pair once, after QK has published scores
 * and final per-head statistics; no extra score recomputation or reduction. */
__global__ void prepare_pv_probabilities(const float *scores,const float *stats,
    __half *probabilities,unsigned stride) {
    const unsigned pair=blockIdx.x*blockDim.x+threadIdx.x;
    if(pair>=stride/2)return;
    const size_t head=blockIdx.y;
    const size_t score_at=head*stride+(size_t)pair*2;
    const float maximum=stats[head*2],sum=stats[head*2+1];
    const float a=scores[score_at],b=scores[score_at+1];
    const bool live=isfinite(maximum) && sum>0;
    const float pa=live && isfinite(a)?__expf(a-maximum):0.0f;
    const float pb=live && isfinite(b)?__expf(b-maximum):0.0f;
    reinterpret_cast<__half2 *>(probabilities)[score_at/2]=
        __floats2half2_rn(pa,pb);
}
#endif

/* 32 heads share gathered K. Limit each QK reduction tile to64 dimensions
 * instead of holding512-dimensional fragments in registers. Original Qwen
 * fragment layout: lane&15 selects an A row/B column; accumulator i stores
 * row2*i+lane/16. Padded LDS rows retain16-byte fragment alignment. */
__launch_bounds__(256,2) __global__ void latent_qk_stats(
    const __half *query,const __half *latent,const int32_t *selected,
    float *scores,float *stats,unsigned position,unsigned stride) {
    const unsigned tid=threadIdx.x,lane=tid&31,sub=lane&15,half=lane>>4,wave=tid>>5;
    const unsigned row=blockIdx.x,h0=blockIdx.y*32,visible=position+row+1;
    const unsigned count=visible<=2048?visible:2051;
    const unsigned rb=wave&1,kb=wave>>1;
    query+=(size_t)row*64*512;selected+=(size_t)row*2051;
    __shared__ __attribute__((aligned(16))) __half qtile[32][72],ktile[64][72];
    __shared__ float tile[32][72];
    __shared__ int32_t ids[64];
    float maximum=-INFINITY;
#if !LIE_GLM53_PV_SUM_IN_PV
    float total=0;
#endif
    const unsigned head=tid/8,segment=tid%8;
    for(unsigned start=0;start<stride;start+=64) {
        if(tid<64) {
            int32_t id=start+tid<count?selected[start+tid]:-1;
            ids[tid]=id>=0 && (unsigned)id<visible?id:-1;
        }
        __syncthreads();
        v8f acc={};
        for(unsigned d=0;d<512;d+=64) {
            /* Each lane owns one aligned 16-byte query fragment and two key
             * fragments. Retain the same F16 bits and WMMA reduction order. */
            {
                unsigned head=tid/8,offset=(tid%8)*8;
                uint4 packed=*reinterpret_cast<const uint4 *>(
                    query+(h0+head)*512+d+offset);
                *reinterpret_cast<uint4 *>(&qtile[head][offset])=packed;
            }
            for(unsigned i=tid;i<64*8;i+=256) {
                unsigned key=i/8,offset=(i%8)*8;
                int32_t id=ids[key];
                uint4 packed=make_uint4(0,0,0,0);
                if(id>=0)packed=*reinterpret_cast<const uint4 *>(
                    latent+(size_t)id*512+d+offset);
                *reinterpret_cast<uint4 *>(&ktile[key][offset])=packed;
            }
            __syncthreads();
#pragma unroll
            for(unsigned k=0;k<4;++k)
                acc=Wmma(LoadFrag(&qtile[rb*16+sub][k*16]),
                    LoadFrag(&ktile[kb*16+sub][k*16]),acc);
            __syncthreads();
        }
#pragma unroll
        for(unsigned i=0;i<8;++i)
            tile[rb*16+2*i+half][kb*16+sub]=acc[i];
        __syncthreads();
        float local_max=-INFINITY;
#if !LIE_GLM53_PV_SUM_IN_PV
        float values[8];
#endif
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            unsigned key=segment*8+i;
            float value=ids[key]>=0?tile[head][key]:-INFINITY;
            scores[((size_t)row*64+h0+head)*stride+start+key]=value;
            local_max=fmaxf(local_max,value);
#if !LIE_GLM53_PV_SUM_IN_PV
            values[i]=value;
#endif
        }
#pragma unroll
        for(unsigned offset=1;offset<8;offset<<=1)
            local_max=fmaxf(local_max,__shfl_xor(local_max,offset));
        float next=fmaxf(maximum,local_max);
#if LIE_GLM53_PV_SUM_IN_PV
        maximum=next;
#else
        float sum=0;
#pragma unroll
        for(unsigned i=0;i<8;++i)
            sum+=isfinite(values[i])?__expf(values[i]-next):0;
#pragma unroll
        for(unsigned offset=1;offset<8;offset<<=1)sum+=__shfl_xor(sum,offset);
        total=total*(isfinite(maximum)?__expf(maximum-next):0)+sum;maximum=next;
#endif
        __syncthreads();
    }
    if(segment==0) {
        size_t at=((size_t)row*64+h0+head)*2;
        stats[at]=maximum;
#if LIE_GLM53_PV_SUM_IN_PV
        stats[at+1]=0;
#else
        stats[at+1]=total;
#endif
    }
}

/* Separate PV avoids repeatedly rescaling a512-wide output accumulator.
 * Only16 gathered values are staged at once. Both operands use the selected
 * Qwen half fragments and F32 WMMA accumulation; final latent output is F32.
 * The opt-in denominator variant sums the same F32 exponentials already
 * produced here and removes their duplicate QK evaluation. Its reduction
 * order differs from the default and requires independent GPU qualification. */
#if LIE_GLM53_PV_HEAD64
#if LIE_GLM53_PV_4WAVE_SPLIT4
__launch_bounds__(128,1)
#else
__launch_bounds__(512,1)
#endif
#else
__launch_bounds__(256,2)
#endif
__global__ void latent_pv(
    const __half *latent,const int32_t *selected,const float *scores,
    const float *stats,const __half *precomputed,float *out,unsigned position,unsigned stride) {
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
    (void)scores;
#else
    (void)precomputed;
#endif
    const unsigned tid=threadIdx.x,lane=tid&31,sub=lane&15,half=lane>>4,wave=tid>>5;
    const unsigned row=blockIdx.x,h0=(blockIdx.y/kPvOutputSplits)*kPvHeads;
    const unsigned d0=(blockIdx.y%kPvOutputSplits)*kPvOutputWidth;
    const unsigned visible=position+row+1;
    const unsigned count=visible<=2048?visible:2051;
    selected+=(size_t)row*2051;
    /* Bank i is not reused until i+2. The barrier before each WMMA also
     * retires every thread's reads of i-1 before i-1 can be written again. */
    __shared__ __half probabilities[kPvLdsBanks][kPvHeads][24];
    __shared__ __half values[kPvLdsBanks][kPvOutputWidth][24];
#if LIE_GLM53_PV_SUM_IN_PV
    __shared__ float denominators[kPvHeads];
    if(tid<kPvHeads)denominators[tid]=0;
    __syncthreads();
#endif
    /* Output splits repeat probability staging but own disjoint latent
     * dimensions. Each CTA holds fewer WMMA accumulators and value rows. */
    v8f acc[kPvHeadBlocks][kPvDimTiles]={};
    for(unsigned start=0;start<count;start+=16) {
        const unsigned bank=(start/16)&(kPvLdsBanks-1);
#if LIE_GLM53_PV_PACKED_PROBS
        /* Two adjacent keys share a head and one aligned 32-bit LDS store.
         * The QK pass has already filled invalid score slots with -inf. */
#if LIE_GLM53_PV_4WAVE_SPLIT4
        for(unsigned head_base=0;head_base<kPvHeads;head_base+=kPvThreads/8) {
            unsigned head=head_base+tid/8,key=(tid&7)*2;
#else
        {
            unsigned head=tid/8,key=(tid&7)*2;
#endif
            size_t at=(size_t)row*64+h0+head;
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
            *reinterpret_cast<__half2 *>(&probabilities[bank][head][key])=
                *reinterpret_cast<const __half2 *>(precomputed+at*stride+start+key);
#else
            float maximum=stats[at*2],sum=stats[at*2+1];
            float score0=scores[at*stride+start+key];
            float score1=scores[at*stride+start+key+1];
            float probability0=isfinite(maximum) && sum>0 && isfinite(score0)?
                __expf(score0-maximum):0;
            float probability1=isfinite(maximum) && sum>0 && isfinite(score1)?
                __expf(score1-maximum):0;
            *reinterpret_cast<__half2 *>(&probabilities[bank][head][key])=
                __floats2half2_rn(probability0,probability1);
#endif
        }
#else
        for(unsigned i=tid;i<kPvHeads*16;i+=kPvThreads) {
            unsigned head=i/16,key=i%16;size_t at=((size_t)row*64+h0+head);
            float maximum=stats[at*2];
            float score=scores[at*stride+start+key];
#if LIE_GLM53_PV_SUM_IN_PV
            float probability=isfinite(maximum) && isfinite(score)?
                __expf(score-maximum):0;
            float subtotal=probability;
#pragma unroll
            for(unsigned offset=8;offset;offset>>=1)
                subtotal+=__shfl_down(subtotal,offset,16);
            if(!key)denominators[head]+=subtotal;
#else
            float sum=stats[at*2+1];
            float probability=isfinite(maximum) && sum>0 && isfinite(score)?
                __expf(score-maximum):0;
#endif
            probabilities[bank][head][key]=__float2half_rn(probability);
        }
#endif
        /* 16-byte global loads are contiguous within each latent row;
         * the padded LDS transpose feeds the B fragments directly. */
        for(unsigned i=tid;i<16*(kPvOutputWidth/8);i+=kPvThreads) {
            unsigned key=i/(kPvOutputWidth/8),d=(i%(kPvOutputWidth/8))*8;
            int32_t id=start+key<count?selected[start+key]:-1;
            uint4 packed=make_uint4(0,0,0,0);
            if(id>=0 && (unsigned)id<visible)
                packed=*reinterpret_cast<const uint4 *>(latent+(size_t)id*512+d0+d);
            const __half *v=reinterpret_cast<const __half *>(&packed);
#pragma unroll
            for(unsigned j=0;j<8;++j)values[bank][d+j][key]=v[j];
        }
        __syncthreads();
#pragma unroll
        for(unsigned t=0;t<kPvDimTiles;++t) {
            v16h v=LoadFrag(&values[bank][(wave+t*kPvWaves)*16+sub][0]);
#pragma unroll
            for(unsigned rb=0;rb<kPvHeadBlocks;++rb)
                acc[rb][t]=Wmma(LoadFrag(&probabilities[bank][rb*16+sub][0]),v,acc[rb][t]);
        }
#if !LIE_GLM53_PV_LDS_DOUBLE
        __syncthreads();
#endif
    }
#pragma unroll
    for(unsigned rb=0;rb<kPvHeadBlocks;++rb) {
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            unsigned head=h0+rb*16+2*i+half;
            size_t at=(size_t)row*64+head;float maximum=stats[at*2];
#if LIE_GLM53_PV_SUM_IN_PV
            float sum=denominators[rb*16+2*i+half];
#else
            float sum=stats[at*2+1];
#endif
#pragma unroll
            for(unsigned t=0;t<kPvDimTiles;++t)
                out[at*512+d0+(wave+t*kPvWaves)*16+sub]=
                    isfinite(maximum) && sum>0?acc[rb][t][i]/sum:0;
        }
    }
}
}
extern "C" int lie_glm53_qwen_latent_prefill_launch(void *opaque,
    const lie_glm53_latent_prefill_plan *plan,const float *query,const void *latent,
    const int32_t *selected,void *workspace,float *out) {
    lie_glm53_latent_prefill_plan p;
    if(!opaque || !plan || !query || !latent || !selected || !workspace || !out ||
       lie_glm53_latent_prefill_plan_make(plan->position,plan->tokens,plan->capacity,&p,nullptr)!=LIE_OK)
        return int(hipErrorInvalidValue);
    hipStream_t stream=static_cast<hipStream_t>(opaque);
    __half *narrowed=static_cast<__half *>(workspace);
    float *scores=reinterpret_cast<float *>(static_cast<unsigned char *>(workspace)+p.score_offset);
    float *stats=reinterpret_cast<float *>(static_cast<unsigned char *>(workspace)+p.stats_offset);
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
    __half *probabilities=reinterpret_cast<__half *>(static_cast<unsigned char *>(workspace)+p.prob_offset);
#else
    __half *probabilities=nullptr;
#endif
    for(unsigned offset=0;offset<p.tokens;offset+=p.slice_tokens) {
        unsigned n=p.tokens-offset;if(n>p.slice_tokens)n=p.slice_tokens;
        size_t count=(size_t)n*64*512;
        hipLaunchKernelGGL(glm53_qwen_latent::narrow_scaled_query,
            dim3((count+255)/256),dim3(256),0,stream,query+(size_t)offset*64*512,narrowed,count);
        hipError_t rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
        hipLaunchKernelGGL(glm53_qwen_latent::latent_qk_stats,dim3(n,2),dim3(256),0,stream,
            narrowed,static_cast<const __half *>(latent),selected+(size_t)offset*2051,
            scores,stats,p.position+offset,p.score_stride);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
        hipLaunchKernelGGL(glm53_qwen_latent::prepare_pv_probabilities,
            dim3((p.score_stride/2+255)/256,n*64),dim3(256),0,stream,
            scores,stats,probabilities,p.score_stride);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
#endif
        hipLaunchKernelGGL(glm53_qwen_latent::latent_pv,
            dim3(n,(64/glm53_qwen_latent::kPvHeads)*glm53_qwen_latent::kPvOutputSplits),
            dim3(glm53_qwen_latent::kPvThreads),0,stream,
            static_cast<const __half *>(latent),selected+(size_t)offset*2051,scores,stats,probabilities,
            out+(size_t)offset*64*512,p.position+offset,p.score_stride);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    }
    return int(hipSuccess);
}
