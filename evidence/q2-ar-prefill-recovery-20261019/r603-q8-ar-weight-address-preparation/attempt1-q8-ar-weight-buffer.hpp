// SPDX-License-Identifier: MIT
// Private original-byte address transport; no model registration or conversion.
#ifndef LIE_QUALIFICATION_Q8_AR_WEIGHT_BUFFER_HPP
#define LIE_QUALIFICATION_Q8_AR_WEIGHT_BUFFER_HPP
#include <hip/hip_runtime.h>
#include "q8-ar-weight-address.h"
#include "lie/qwen_ssm_q8_address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "The private Q8 AR buffer resource is qualified only for gfx1151"
#endif
namespace lie::qwen_hip::vector {
__device__ __forceinline__ __amdgpu_buffer_rsrc_t Q8ArWeightResource(
    const void *base,uint32_t rows) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base),0,
      rows*80U*34U,LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
}
__device__ __forceinline__ uint16_t Q8ArWeightScale(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  return static_cast<uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(resource,offset,0,0));
}
__device__ __forceinline__ uint2 Q8ArWeightCodes(
    __amdgpu_buffer_rsrc_t resource,uint32_t offset) {
  return __builtin_bit_cast(uint2,__builtin_amdgcn_raw_buffer_load_b64(resource,offset,0,0));
}
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_weight_buffer(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#define LIE_QWEN_Q8_K_WEIGHT_BUFFER 1
#include "../../kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
#undef LIE_QWEN_Q8_K_WEIGHT_BUFFER
#undef LIE_QWEN_Q8_K_PLANAR
}
}
#endif
