// SPDX-License-Identifier: MIT
// The ordinary fixed numerical control is included unchanged. No model route.
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
#include "hc-down-panel-pair-probe.h"
#include "../../kernels/hip/qwen_flash/hc_down_panel_pair.hpp"
extern "C" const void *lie_qualify_hc_down_panel_pair_kernel(unsigned variant) {
    using namespace lie::qwen_hip::hc_down;
    if (variant == LIE_HCD_PANEL_NATIVE)
        return reinterpret_cast<const void *>(HcDownFixedSurfaceKernel);
    if (variant == LIE_HCD_PANEL_PAIR)
        return reinterpret_cast<const void *>(HcDownPanelPairKernel);
    return nullptr;
}
#include "hc-down-panel-pair-entry.inc"
