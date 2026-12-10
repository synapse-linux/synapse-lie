// SPDX-License-Identifier: MIT AND Apache-2.0
// Original packed IQ2 F16->F32 scale, BF16 codebook, signed FMA and packed RNE.
// Only the complete FP32 scale lifetime changes: once per K32, both K16 uses.
#pragma once
#include "cuda_spark_iq2_k32_scale_cache.h"
#if defined(LIE_IQ2_ROW_WORD_PAIR_LOAD) && LIE_IQ2_ROW_WORD_PAIR_LOAD
#include "iq2_shared_word_pair.cuh"
#if defined(LIE_IQ2_ROW_AUX_CACHE) && LIE_IQ2_ROW_AUX_CACHE
#error "Word-pair load retains the original auxiliary lifetime"
#endif
#endif
#if defined(LIE_IQ2_ROW_FP32_PAIR) && LIE_IQ2_ROW_FP32_PAIR
#include "iq2_fp32_pair.cuh"
#endif
template<int NT> struct iq2_k32_scale_cache {
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
    static_assert(NT==1,"Private complete N64/eight-warp scale owner");
#else
    static_assert(NT==2,"Private complete N128/eight-warp scale owner");
#endif
    float scale[NT][2];
#if defined(LIE_IQ2_ROW_AUX_CACHE) && LIE_IQ2_ROW_AUX_CACHE
    // The original auxiliary word is already loaded to construct scale. Its
    // four sign subgroups belong to the same K32 payload; no repacking or
    // floating-point recomputation is needed for the two K16 consumers.
    uint32_t aux[NT][2];
#endif
};
template<int NT>
__device__ __forceinline__ void prepare_iq2_k32_scale_cache(
    iq2_k32_scale_cache<NT> &prepared,const uint8_t *headers,
    const uint8_t *payloads,int wn,int lane) {
    #pragma unroll
    for(int j=0;j<NT;++j) {
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
        const uint32_t row=lie_iq2_n64_scale_row((uint32_t)wn,(uint32_t)lane);
#else
        const uint32_t row=lie_spark_iq2_k32_scale_row((uint32_t)wn,(uint32_t)j,(uint32_t)lane);
#endif
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=headers+(size_t)tile*128u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=payloads+(size_t)tile*512u+(matrix*32u+local_row)*8u;
            const uint32_t aux=load_u32(payload+4u);
#if defined(LIE_IQ2_ROW_AUX_CACHE) && LIE_IQ2_ROW_AUX_CACHE
            prepared.aux[j][matrix]=aux;
#endif
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const float d=__half2float(__ushort_as_half(half));
            prepared.scale[j][matrix]=d*((float)((aux>>27u)|1u)*0.125f);
        }
    }
}
__device__ __forceinline__ float iq2_k32_scale_weight(
    float scale,float magnitude,uint32_t sign) {
    const float signed_magnitude=sign?-magnitude:magnitude;
    return __fmaf_rn(signed_magnitude,scale,0.f);
}
template<int NT>
__device__ __forceinline__ void decode_packed_iq2_pair_k32_scale_cache(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const iq2_k32_scale_cache<NT> &prepared,const uint8_t *payloads,
    uint32_t local_k,int wn,int lane) {
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u,byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
#if defined(LIE_IQ2_ROW_LARGE_N64_K64) && LIE_IQ2_ROW_LARGE_N64_K64
        const uint32_t row=lie_iq2_n64_scale_row((uint32_t)wn,(uint32_t)lane);
#else
        const uint32_t row=lie_spark_iq2_k32_scale_row((uint32_t)wn,(uint32_t)j,(uint32_t)lane);
#endif
        const uint32_t tile=row/32u,local_row=row%32u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=payloads+(size_t)tile*512u+(matrix*32u+local_row)*8u;
#if defined(LIE_IQ2_ROW_AUX_CACHE) && LIE_IQ2_ROW_AUX_CACHE
            const uint32_t codes=load_u32(payload),aux=prepared.aux[j][matrix];
#else
#if defined(LIE_IQ2_ROW_WORD_PAIR_LOAD) && LIE_IQ2_ROW_WORD_PAIR_LOAD
            const uint2 words=load_iq2_shared_word_pair(payload);
            const uint32_t codes=words.x,aux=words.y;
#else
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
#endif
#endif
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            const uint32_t grids[2]={
                __ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c0*4u+byte/2u),
                __ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c1*4u+byte/2u)};
            const uint32_t s0=(aux>>(7u*sub))&127u,s1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs[2]={s0^((__popc(s0)&1u)<<7u),s1^((__popc(s1)&1u)<<7u)};
            #pragma unroll
            for(int h=0;h<2;++h) {
#if defined(LIE_IQ2_ROW_FP32_PAIR) && LIE_IQ2_ROW_FP32_PAIR
                fragments[matrix].b[j][0][h]=lie_iq2_fp32_pair::reconstruct(
                    grids[h],signs[h]>>byte,prepared.scale[j][matrix]);
#else
                float weights[2];
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t bits=((grids[h]>>(v*16u))&65535u)<<16u;
                    weights[v]=iq2_k32_scale_weight(prepared.scale[j][matrix],
                        __uint_as_float(bits),(signs[h]>>(byte+(uint32_t)v))&1u);
                }
                fragments[matrix].b[j][0][h]=lie_iq2_pair_rne::pack(weights[0],weights[1]);
#endif
            }
        }
    }
}
