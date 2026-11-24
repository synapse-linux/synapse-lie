// SPDX-License-Identifier: MIT
// Typed installed compiler API, one original expert per resource; no CK dependency.
#ifndef LIE_QWEN_IQ2_WEIGHT_BUFFER_HPP
#define LIE_QWEN_IQ2_WEIGHT_BUFFER_HPP
#include <hip/hip_runtime.h>
#include "lie/qwen_iq2_weight_address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private IQ2 weight resources require gfx1151"
#endif
__device__ __forceinline__ __amdgpu_buffer_rsrc_t lie_iq2_weight_buffer(
    const void *base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base),0,
      LIE_IQ2_WEIGHT_EXPERT_BYTES,LIE_IQ2_WEIGHT_RESOURCE_FLAGS);
}
__device__ __forceinline__ uint2 lie_iq2_weight_buffer_codes(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  const auto value=__builtin_amdgcn_raw_buffer_load_b64(resource,offset,0,0);
  return __builtin_bit_cast(uint2,value);
}
__device__ __forceinline__ uint16_t lie_iq2_weight_buffer_scale(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  return static_cast<uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(resource,offset,0,0));
}
#endif
