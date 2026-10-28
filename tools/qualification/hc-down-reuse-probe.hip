// SPDX-License-Identifier: MIT
// Compile the selected fixed body unchanged beside the two private variants.
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
#include "../../kernels/hip/qwen_flash/hc_down_reuse.hpp"
#include "hc-down-reuse-map.h"
extern "C" const void* lie_qualify_hc_down_reuse_kernel(unsigned variant) {
 using namespace lie::qwen_hip::hc_down;
 switch(variant){
 case LIE_HCD_SELECTED:return reinterpret_cast<const void*>(HcDownFixedSurfaceKernel);
 case LIE_HCD_MATCHED_BK128:return reinterpret_cast<const void*>(HcDownReuseKernel<64,32,16,16,128>);
 case LIE_HCD_REUSE_160X64:return reinterpret_cast<const void*>(HcDownReuseKernel<160,64,80,16,128>);
 default:return nullptr;
 }
}
#include "hc-down-reuse-entry.inc"
