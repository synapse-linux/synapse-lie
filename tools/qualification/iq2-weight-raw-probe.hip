// SPDX-License-Identifier: MIT
// Integer-only original66-byte transport; each scale/code group is observable.
#include "../../kernels/hip/qwen_flash/iq2_weight_buffer.hpp"
#if !defined(LIE_IQ2_PRIVATE_BYTE_QUALIFIER) || !LIE_IQ2_PRIVATE_BYTE_QUALIFIER
#error "Original-IQ2 raw transport is a private qualifier only"
#endif
template<int Mode>
__global__ __launch_bounds__(256) void LieIq2WeightRawTransport(
    const uint8_t *__restrict__ source,uint8_t *__restrict__ output,uint32_t experts) {
  static_assert(Mode>=0 && Mode<=2);
  const uint32_t expert=blockIdx.y,feature=blockIdx.x*128,tid=threadIdx.x;
  if(expert>=experts || feature>=640)return;
  const uint8_t *base=source+uint64_t(expert)*LIE_IQ2_WEIGHT_EXPERT_BYTES;
  const auto resource=lie_iq2_weight_buffer(base);
  const uint32_t row=feature+tid/2;
  const uint32_t row_offset=lie_iq2_weight_row_offset(feature,tid);
  for(uint32_t stage=0;stage<80;stage+=2) {
    const uint32_t group=stage+tid%2;
    const uint32_t scale_offset=lie_iq2_weight_scale_offset(row_offset,group);
    const uint32_t code_offset=lie_iq2_weight_code_offset(scale_offset,group);
    uint16_t scale;uint2 codes;
    if constexpr(Mode==2) {
      scale=lie_iq2_weight_buffer_scale(resource,scale_offset);
      codes=lie_iq2_weight_buffer_codes(resource,code_offset);
    } else if constexpr(Mode==1) {
      __builtin_memcpy(&scale,base+scale_offset,2);
      __builtin_memcpy(&codes,base+code_offset,8);
    } else {
      const uint64_t original=((uint64_t(expert)*640+row)*660)+(group/8)*66;
      __builtin_memcpy(&scale,source+original,2);
      __builtin_memcpy(&codes,source+original+2+(group%8)*8,8);
    }
    const uint64_t record=((uint64_t(expert)*640+row)*80+group)*10;
    __builtin_memcpy(output+record,&scale,2);
    __builtin_memcpy(output+record+2,&codes,8);
  }
}
template __global__ void LieIq2WeightRawTransport<0>(const uint8_t *,uint8_t *,uint32_t);
template __global__ void LieIq2WeightRawTransport<1>(const uint8_t *,uint8_t *,uint32_t);
template __global__ void LieIq2WeightRawTransport<2>(const uint8_t *,uint8_t *,uint32_t);
