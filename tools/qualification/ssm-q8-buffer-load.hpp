// SPDX-License-Identifier: MIT
// Typed compiler API use; configuration is gfx1151-only, not a CK dependency.
#ifndef LIE_QUALIFICATION_SSM_Q8_BUFFER_LOAD_HPP
#define LIE_QUALIFICATION_SSM_Q8_BUFFER_LOAD_HPP
#include <hip/hip_runtime.h>
#include "ssm-q8-address.h"

__device__ __forceinline__ __amdgpu_buffer_rsrc_t lie_ssm_q8_buffer(const void *base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base),0,
      LIE_SSM_Q8_BYTES,LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
}

__device__ __forceinline__ uint16_t lie_ssm_q8_buffer_scale(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  return static_cast<uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(resource,offset,0,0));
}

__device__ __forceinline__ uint4 lie_ssm_q8_buffer_codes(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  const auto value=__builtin_amdgcn_raw_buffer_load_b128(resource,offset,0,0);
  return __builtin_bit_cast(uint4,value);
}
#endif
