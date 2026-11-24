// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same original HC expert order, normalization, injection and four barriers.
#include "../../kernels/hip/qwen_flash/hc_moe_balanced.hpp"
#include "hc-moe-balanced-probe.h"
extern "C" const void* lie_qualify_hc_moe_balanced_kernel(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate?reinterpret_cast<const void*>(HcMoeBalancedPrepareKernel)
                  :reinterpret_cast<const void*>(HcMoeHalfIssueFenceKernel);
}
#define lie_qualify_hc_moe_wave_scale lie_qualify_hc_moe_balanced
#define HcMoeHalfWaveScaleKernel HcMoeBalancedPrepareKernel
#define HcMoeHalfRegisterEvenKernel HcMoeHalfIssueFenceKernel
#include "hc-moe-wave-scale-entry.inc"
#undef HcMoeHalfRegisterEvenKernel
#undef HcMoeHalfWaveScaleKernel
#undef lie_qualify_hc_moe_wave_scale
