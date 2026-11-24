// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "../../kernels/hip/qwen_flash/hc_moe_issue_fence.hpp"
#include "hc-moe-issue-fence-probe.h"
extern "C" const void* lie_qualify_hc_moe_issue_fence_kernel(bool candidate){
 using namespace lie::qwen_hip::hc;
 return candidate?reinterpret_cast<const void*>(HcMoeHalfIssueFenceKernel)
                 :reinterpret_cast<const void*>(HcMoeHalfRegisterEvenKernel);
}
// Reuse the exact original16-argument borrowed binding and launch implementation.
#define lie_qualify_hc_moe_wave_scale lie_qualify_hc_moe_issue_fence
#define HcMoeHalfWaveScaleKernel HcMoeHalfIssueFenceKernel
#include "hc-moe-wave-scale-entry.inc"
#undef HcMoeHalfWaveScaleKernel
#undef lie_qualify_hc_moe_wave_scale
