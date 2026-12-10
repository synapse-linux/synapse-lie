// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from the project's original packed IQ2 prefill and BF16 codebook
// consumer. Only compressed operand lifetime/addressing changes; reconstruction,
// route ownership, MMA/FMA and output rounding remain original.
// Included inside the qwen4exp_q2_experts.cu anonymous namespace.

#if defined(LIE_IQ2_SMALL_FULL_OUTPUT_BUILD) && LIE_IQ2_SMALL_FULL_OUTPUT_BUILD
template<bool FULL_COLUMNS=false>
#endif
__device__ __forceinline__ void queue_iq2_streamed_slice(
    const uint8_t *expert,uint32_t blocks_k,uint32_t index,uint32_t out_first,
    uint32_t output_rows,uint8_t *headers,uint8_t *payloads,int tid,uint32_t tile_bytes) {
    const uint32_t group=index%8u;
    if(!group)for(uint32_t at=(uint32_t)tid;at<32u;at+=256u) {
        const uint32_t tile=at/8u,offset=(at%8u)*16u;
        const uint32_t first=out_first+tile*32u;
        const bool valid=
#if defined(LIE_IQ2_SMALL_FULL_OUTPUT_BUILD) && LIE_IQ2_SMALL_FULL_OUTPUT_BUILD
            FULL_COLUMNS||
#endif
            first<output_rows;
        const uint8_t *source=valid?expert+lie_spark_iq2_stream_block_index(first/32u,blocks_k,index)*tile_bytes+offset:expert;
        async_copy_16(headers+(size_t)(lie_spark_iq2_stream_header_slot(index)*512u)+tile*128u+offset,source,valid?16:0);
    }
    for(uint32_t at=(uint32_t)tid;at<128u;at+=256u) {
        const uint32_t tile=at/32u,offset=(at%32u)*16u;
        const uint32_t first=out_first+tile*32u;
        const bool valid=
#if defined(LIE_IQ2_SMALL_FULL_OUTPUT_BUILD) && LIE_IQ2_SMALL_FULL_OUTPUT_BUILD
            FULL_COLUMNS||
#endif
            first<output_rows;
        const uint8_t *source=valid?expert+lie_spark_iq2_stream_block_index(first/32u,blocks_k,index)*tile_bytes+128u+group*512u+offset:expert;
        async_copy_16(payloads+(size_t)lie_spark_iq2_stream_payload_slot(index)*2048u+tile*512u+offset,source,valid?16:0);
    }
}

template<int NT,bool COFACTOR=false,bool PAIR_RNE=false>
__device__ __forceinline__ void decode_packed_iq2_pair_streamed_k32(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const uint8_t *headers,const uint8_t *payloads,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u;
    const uint32_t byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        if(out_first+row>=output_rows)continue;
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=headers+(size_t)tile*128u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=payloads+(size_t)tile*512u+(matrix*32u+local_row)*8u;
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            // Magnitudes8/25/43 are exactly representable as BF16. Two
            // native bit patterns arrive in one aligned U32, without I2F.
            const uint32_t v0=__ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c0*4u+byte/2u);
            const uint32_t v1=__ldg(lie_qwen4exp_iq2xxs_bf16_pairs+c1*4u+byte/2u);
            const uint32_t sign0=(aux>>(7u*sub))&127u;
            const uint32_t sign1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs0=sign0^((__popc(sign0)&1u)<<7u);
            const uint32_t signs1=sign1^((__popc(sign1)&1u)<<7u);
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const float d=__half2float(__ushort_as_half(half));
            const float scale=d*((float)((aux>>27u)|1u)*0.125f);
            const uint32_t grids[2]={v0,v1};
            const uint32_t signs[2]={signs0,signs1};
            if constexpr(PAIR_RNE) {
            #pragma unroll
            for(int h=0;h<2;++h) {
                float weights[2]={};
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t lane_byte=byte+(uint32_t)v;
                    const uint32_t bits=((grids[h]>>(v*16u))&65535u)<<16u;
                    const float mag=__uint_as_float(bits);
                    const float signed_mag=(signs[h]&(1u<<lane_byte))?-mag:mag;
                    float weight;
#if LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE
                    if constexpr(COFACTOR)
                        weight=lie_iq2_cofactor::weight(d,half,aux,bits>>16u,
                            (signs[h]>>lane_byte)&1u);
                    else
#endif
                        weight=__fmaf_rn(signed_mag,scale,0.f);
                    weights[v]=weight;
                }
                fragments[matrix].b[j][0][h]=lie_iq2_pair_rne::pack(weights[0],weights[1]);
            }
            } else {
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t word=0u;
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t lane_byte=byte+(uint32_t)v;
                    const uint32_t bits=((grids[h]>>(v*16u))&65535u)<<16u;
                    const float mag=__uint_as_float(bits);
                    const float signed_mag=(signs[h]&(1u<<lane_byte))?-mag:mag;
                    float weight;
#if LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE
                    if constexpr(COFACTOR)
                        weight=lie_iq2_cofactor::weight(d,half,aux,bits>>16u,
                            (signs[h]>>lane_byte)&1u);
                    else
#endif
                        weight=__fmaf_rn(signed_mag,scale,0.f);
                    word|=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(weight))<<(v*16);
                }
                fragments[matrix].b[j][0][h]=word;
            }
            }
        }
    }
}
