// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from iq2_streamed_k64_helpers.cuh; same original compressed bytes.
// Four consecutive K32 slices, two banks. Reconstruction/MMA are unchanged.
// Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}, TensorFold-LICENSE.
#include "cuda_spark_iq2_large_k128.h"
__device__ __forceinline__ void queue_iq2_streamed_k128_slice(
    const uint8_t *expert,uint32_t blocks_k,uint32_t index,uint32_t out_first,
    uint32_t output_rows,uint8_t *headers,uint8_t *payloads,int tid,uint32_t tile_bytes) {
    (void)tile_bytes; // The C17 owner admits only compact 4224-byte tiles.
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT
    (void)output_rows; // All five validated N128 columns are complete.
#endif
    if(!(index%2u)&&tid<32) {
        const uint32_t tile=(uint32_t)tid/8u,offset=((uint32_t)tid%8u)*16u;
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT
        const bool valid=true;
#else
        const bool valid=out_first+tile*32u<output_rows;
#endif
        const uint8_t *source=valid?expert+
            ((uint64_t)(out_first/32u+tile)*blocks_k+index/2u)*4224u+offset:expert;
        async_copy_16(headers+lie_iq2_k128_header_slot(index)*512u+
            tile*128u+offset,source,valid?16:0);
    }
    #pragma unroll
    for(uint32_t at=(uint32_t)tid;at<512u;at+=256u) {
#if defined(LIE_IQ2_ROW_FULL_OUTPUT) && LIE_IQ2_ROW_FULL_OUTPUT
        const bool valid=true;
#else
        const uint32_t tile=(at%128u)/32u;
        const bool valid=out_first+tile*32u<output_rows;
#endif
        const uint8_t *source=valid?expert+
            lie_iq2_k128_source_offset(out_first/32u,blocks_k,index,at):expert;
        async_copy_16(payloads+lie_iq2_k128_payload_offset(index,at),source,valid?16:0);
    }
}
