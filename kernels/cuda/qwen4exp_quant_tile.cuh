// SPDX-License-Identifier: MIT AND Apache-2.0
// Encoding adaptation of Spark's integer-dot/group-affine decode algorithm.
// Original IQ2_XXS/Q2_K blocks stay compressed; prefill is a separate operand.
#pragma once
#include "spark_decode_tile.cuh"

namespace lie_qwen4exp_quant {
struct value {
    float q, scale, bias;
    __device__ __forceinline__ float weight() const {
        return __fmaf_rn(q,scale,bias);
    }
};

/* Loader(n,k) returns the original integer, scale and bias, for one K64
 * activation tile. IQ2 groups have 32 values; Q2_K has 16-value affine groups.
 * Accumulator coordinates use the same LaneTile geometry as the MMA operand. */
template<int GROUP,bool BIASED,int MT,int NT,class Loader>
__device__ __forceinline__ void decode(
    lie_spark_decode::tile16<true,NT> (&acc)[MT],const __nv_bfloat16 *x,
    Loader load) {
    using Tile=lie_spark_decode::tile16<true,NT>;
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int group=0;group<64;group+=GROUP) {
        Tile dot[MT];
        #pragma unroll
        for(int mi=0;mi<MT;++mi)dot[mi].clear();
        #pragma unroll
        for(int kb=group;kb<group+GROUP;kb+=16) {
            auto integer=[&](int nr,int kc) {return load(nr,kc).q;};
            const auto operand=Tile::template decode_source<1>(integer,kb);
            #pragma unroll
            for(int mi=0;mi<MT;++mi) {
                uint32_t a[4];Tile::load_activation_swizzled(a,x+mi*16*64,kb);
                dot[mi].multiply_fragment(a,operand);
            }
        }
        #pragma unroll
        for(int mi=0;mi<MT;++mi) {
            float sums[2]={0.f,0.f};
            if constexpr(BIASED) {
                #pragma unroll
                for(int h=0;h<2;++h) {
                    const int row=mi*16+(lane>>2)+h*8;
                    #pragma unroll
                    for(int k=0;k<GROUP/4;++k)
                        sums[h]+=__bfloat162float(x[lie_spark_decode::activation_at<true>(
                            row,group+(lane&3)*(GROUP/4)+k)]);
                    sums[h]+=__shfl_xor_sync(0xffffffffu,sums[h],1,4);
                    sums[h]+=__shfl_xor_sync(0xffffffffu,sums[h],2,4);
                }
            }
            #pragma unroll
            for(int j=0;j<NT;++j)
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const value quant=load(j*8+(lane&3)*2+v,group);
                    #pragma unroll
                    for(int h=0;h<2;++h) {
                        float result=__fmaf_rn(dot[mi].acc[j][2*h+v],
                            quant.scale,acc[mi].acc[j][2*h+v]);
                        if constexpr(BIASED)result=__fmaf_rn(sums[h],quant.bias,result);
                        acc[mi].acc[j][2*h+v]=result;
                    }
                }
        }
    }
}
}
