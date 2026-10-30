// SPDX-License-Identifier: MIT
// gfx1151 typed compiler resource API; original F16 bytes are transported raw.
#ifndef LIE_QUALIFICATION_SSM_INPUT_BUFFER_LOAD_HPP
#define LIE_QUALIFICATION_SSM_INPUT_BUFFER_LOAD_HPP
#include <hip/hip_runtime.h>
#include "ssm-input-buffer-offset.h"
#include "lie/qwen_ssm_q8_address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private SSM input resources require gfx1151"
#endif
__device__ __forceinline__ __amdgpu_buffer_rsrc_t lie_ssm_input_resource(
    const void *base,uint32_t rows) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base),0,
      rows*LIE_SSM_INPUT_ROW_BYTES,LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
}
__device__ __forceinline__ uint4 lie_ssm_input_load(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  return __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(resource,offset,0,0));
}
#endif
