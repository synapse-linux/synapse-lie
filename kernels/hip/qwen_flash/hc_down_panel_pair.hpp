// SPDX-License-Identifier: MIT
// Same ggml/GSQHalo source pin and MIT notice as hc_down_f16.hip, included by
// the private probe. Original F16 operands and two ordered F32 K16 chains.
// The build composes the numerical body from the retained native source.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private HC paired-panel qualification requires gfx1151"
#endif
namespace lie::qwen_hip::hc_down {
namespace {
__global__ void __launch_bounds__(256, 1) HcDownPanelPairKernel(
    const std::uint16_t *__restrict__ W, const std::uint16_t *__restrict__ X,
    float *__restrict__ D, __half *__restrict__ H) {
    constexpr int BM = LIE_HCD_PANEL_BM, BN = LIE_HCD_PANEL_BN;
    constexpr int WTM = 16, WTN = 16, BK = LIE_HCD_PANEL_BK, NBUF = 1;
    constexpr int M = 320, K = 10240, T = 2048, ldw = K, ldx = K;
    constexpr float scale = 0.25f;
    static_assert(BM == 64 && BN == 32 && BK == 256 && NBUF == 1);
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc-down-panel-pair-body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}
}
