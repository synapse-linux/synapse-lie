// SPDX-License-Identifier: MIT AND Apache-2.0
// Scalar delivery from q2_expert_prefill_helpers.cuh@75e1f9405, restricted to
// the native original-Q2 parent (no lane-table diagnostic). Original header
// loads, FP32 FMA order and independent BF16 RN-even conversion are unchanged.
// Execution provenance: third_party/{TensorFold-LICENSE,MiaAI-TensorFold-LICENSE,
// ds4-spark-top5/LICENSE}; no new quantization or alternate weight layout.
#ifndef LIE_CUDA_Q2_FRAGMENT_ROWS48_SCALAR_CUH
#define LIE_CUDA_Q2_FRAGMENT_ROWS48_SCALAR_CUH
template<int NT>
__device__ __forceinline__ lie_spark_decode::source_fragment<1,NT>
decode_packed_q2_down_scalar_rows64(const uint8_t *stage,uint32_t out_first,
    uint32_t output_rows,uint32_t local_k,int wn,int lane) {
    lie_spark_decode::source_fragment<1,NT> result={};
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
#if !defined(LIE_Q2_FULL_OUTPUT_GRID) || !LIE_Q2_FULL_OUTPUT_GRID
        if(out_first+row>=output_rows)continue;
#endif
        const uint8_t *tile=stage+(size_t)(row/32u)*2688u;
        const uint32_t r=row&31u,group=local_k/16u;
        const uint8_t *plane=tile+128u+group*160u;
        const uint32_t codes=*reinterpret_cast<const uint32_t *>(plane+32u+r*4u);
#if defined(LIE_Q2_CODE_WINDOW) && LIE_Q2_CODE_WINDOW
        const uint32_t code_window=lie_q2_code_window(codes,(uint32_t)lane);
#endif
        const uint32_t scale=plane[r];
        const uint32_t halves=*reinterpret_cast<const uint32_t *>(tile+r*4u);
        const float d=__half2float(__ushort_as_half((uint16_t)halves))*(float)(scale&15u);
        const float bias=-__half2float(__ushort_as_half((uint16_t)(halves>>16u)))*(float)(scale>>4u);
        #pragma unroll
        for(int v=0;v<4;++v) {
#if defined(LIE_Q2_CODE_WINDOW) && LIE_Q2_CODE_WINDOW
            const float q=(float)lie_q2_code_field(code_window,(uint32_t)v);
#else
            const unsigned k=(unsigned)(lane&3)*2u+(v&1u)+(v>>1u)*8u;
            const float q=(float)((codes>>(k*2u))&3u);
#endif
            const float weight=__fmaf_rn(q,d,bias);
            result.b[j][0][v>>1u]|=(uint32_t)__bfloat16_as_ushort(
                __float2bfloat16_rn(weight))<<((v&1u)*16u);
        }
    }
    return result;
}
#endif
