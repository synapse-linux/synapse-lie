// SPDX-License-Identifier: MIT
// Original ggml/GSQHalo HC algorithm, pin and license stay in the included
// native source. The private variant changes only the compiler K16 unroll hint.
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
#include "hc-down-unroll4-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private HC-down unroll qualification requires gfx1151"
#endif

namespace lie::qwen_hip::hc_down {
namespace {
__global__ void __launch_bounds__(256, 1) HcDownUnroll4Kernel(
    const std::uint16_t *__restrict__ W, const std::uint16_t *__restrict__ X,
    float *__restrict__ D, __half *__restrict__ H) {
    constexpr int BM=64, BN=32, WTM=16, WTN=16, BK=256, NBUF=1;
    constexpr int M=320, K=10240, T=2048, ldw=10240, ldx=10240;
    constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc-down-unroll4-body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}
}

extern "C" const void *lie_qualify_hc_down_unroll4_kernel(unsigned variant) {
    using namespace lie::qwen_hip::hc_down;
    if (variant == 0) return reinterpret_cast<const void *>(HcDownFixedSurfaceKernel);
    if (variant == 1) return reinterpret_cast<const void *>(HcDownUnroll4Kernel);
    return nullptr;
}

// Reuse the exact four-pointer enqueue/C17 span owner already qualified for
// this shape. These aliases introduce no new binding or production selector.
#define lie_qualify_hc_down_buffer lie_qualify_hc_down_unroll4
#define HcDownBufferKernel HcDownUnroll4Kernel
#include "hc-down-buffer-entry.inc"
#undef HcDownBufferKernel
#undef lie_qualify_hc_down_buffer
