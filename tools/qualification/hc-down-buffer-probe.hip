// SPDX-License-Identifier: MIT
// Original ggml/GSQHalo HC algorithm and license are retained by the included
// native source. Only its private operand address representation changes.
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
#include "hc-down-buffer-layout.h"
#include "hc-down-buffer-probe.h"
// Reuse the already qualified gfx1151 raw-resource flags, not SSM sizes,
// shapes, decoding or model selection. Each HC resource has its own byte bound.
#include "lie/qwen_ssm_q8_address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private HC-down raw buffer qualification requires gfx1151"
#endif

namespace lie::qwen_hip::hc_down {
namespace {
__device__ __forceinline__ __amdgpu_buffer_rsrc_t HcDownBufferResource(
    const void *base, std::uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base), 0,
        bytes, LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
}
__device__ __forceinline__ HcDownVector4 HcDownBufferLoad(
    __amdgpu_buffer_rsrc_t resource, std::uint32_t offset) {
    const auto value = __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, 0);
    return __builtin_bit_cast(HcDownVector4, value);
}
__global__ void __launch_bounds__(256, 1) HcDownBufferKernel(
    const std::uint16_t *__restrict__ W, const std::uint16_t *__restrict__ X,
    float *__restrict__ D, __half *__restrict__ H) {
    constexpr int BM=64, BN=32, WTM=16, WTN=16, BK=256, NBUF=1;
    constexpr int M=320, K=10240, T=2048;
    constexpr float scale=0.25f;
    static_assert(LIE_HCD_BUFFER_W_BYTES < INT32_MAX &&
                  LIE_HCD_BUFFER_X_BYTES < INT32_MAX);
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc-down-buffer-body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}
}
extern "C" const void *lie_qualify_hc_down_buffer_kernel(unsigned variant) {
    using namespace lie::qwen_hip::hc_down;
    if (variant == 0) return reinterpret_cast<const void *>(HcDownFixedSurfaceKernel);
    if (variant == 1) return reinterpret_cast<const void *>(HcDownBufferKernel);
    return nullptr;
}
#include "hc-down-buffer-entry.inc"
