// SPDX-License-Identifier: MIT
// Typed installed compiler API over the unchanged original Q2 code bytes.
#ifndef LIE_QWEN_Q2_CODE_ADDRESS_HPP
#define LIE_QWEN_Q2_CODE_ADDRESS_HPP
#include <hip/hip_runtime.h>
#include "lie/qwen_q2_code_address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private Q2 code transport requires gfx1151"
#endif
__device__ __forceinline__ __amdgpu_buffer_rsrc_t lie_q2_code_resource(const void *base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base), 0,
        LIE_Q2_CODE_EXPERT_BYTES, LIE_Q2_CODE_RESOURCE_FLAGS);
}
__device__ __forceinline__ uint4 lie_q2_code_buffer128(
    __amdgpu_buffer_rsrc_t resource, uint32_t offset) {
    const auto value = __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, 0);
    return __builtin_bit_cast(uint4, value);
}
#endif
