// SPDX-License-Identifier: MIT
// Private same-F32 delivery axis; not a normal model selector.
#pragma once
#include <hip/hip_runtime.h>
#include "hc-next-weights-address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private HC coefficient addressing requires gfx1151"
#endif
__device__ __forceinline__ __amdgpu_buffer_rsrc_t HcNextWeightsResource(
    const float *base) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<float *>(base), 0,
        LIE_HNW_BYTES, LIE_HNW_RESOURCE_FLAGS);
}
__device__ __forceinline__ float4 HcNextWeightsBuffer128(
    __amdgpu_buffer_rsrc_t resource, std::uint32_t offset) {
    const auto bits = __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, 0);
    return __builtin_bit_cast(float4, bits);
}
