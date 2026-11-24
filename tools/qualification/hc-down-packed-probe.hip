// SPDX-License-Identifier: MIT
// Private LDS-layout and token-reuse controls. The included canonical body
// retains the MIT ggml/GSQHalo license/pin from hc_down_f16.hip. Original F16
// operands, ordered K16/F32 chains, rounding, SiLU and both outputs remain.
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
#include "hc-down-packed-layout.h"
#include "hc-down-packed-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private packed HC qualification requires gfx1151"
#endif
namespace lie::qwen_hip::hc_down {
namespace {
__device__ __forceinline__ v16h HcDownPackedFragment16(
    const std::uint16_t *base, unsigned row, unsigned column, unsigned pitch) {
    // Each original eight-half packet remains aligned/contiguous; a logical
    // K16 fragment may span two permuted packets. Preserve their logical order.
    const HcDownVector4 lo = *(const HcDownVector4 *)(
        base + lie_hcd_packed_offset(row, column, pitch));
    const HcDownVector4 hi = *(const HcDownVector4 *)(
        base + lie_hcd_packed_offset(row, column + 8, pitch));
    return __builtin_bit_cast(v16h,
        __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}
__global__ void __launch_bounds__(256, 1) HcDownPackedControlKernel(
    const std::uint16_t *__restrict__ W, const std::uint16_t *__restrict__ X,
    float *__restrict__ D, __half *__restrict__ H) {
    constexpr int BM=64, BN=32, WTM=16, WTN=16, BK=256, NBUF=1;
    constexpr int M=320, K=10240, T=2048, ldw=10240, ldx=10240;
    constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc-down-packed-body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
__global__ void __launch_bounds__(256, 1) HcDownPackedWideKernel(
    const std::uint16_t *__restrict__ W, const std::uint16_t *__restrict__ X,
    float *__restrict__ D, __half *__restrict__ H) {
    constexpr int BM=64, BN=64, WTM=16, WTN=32, BK=256, NBUF=1;
    constexpr int M=320, K=10240, T=2048, ldw=10240, ldx=10240;
    constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc-down-packed-body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}
}
extern "C" const void *lie_qualify_hc_down_packed_kernel(unsigned variant) {
    using namespace lie::qwen_hip::hc_down;
    if (variant == 0) return reinterpret_cast<const void *>(HcDownFixedSurfaceKernel);
    if (variant == 1) return reinterpret_cast<const void *>(HcDownPackedControlKernel);
    if (variant == 2) return reinterpret_cast<const void *>(HcDownPackedWideKernel);
    return nullptr;
}
#include "hc-down-packed-entry.inc"
