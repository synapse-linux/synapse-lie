// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private wave-owned normalization fold; no normal model selector.
#include "../../kernels/hip/qwen_flash/hc_moe_wave_scale.hpp"
#include "hc-moe-wave-scale-probe.h"
extern "C" const void* lie_qualify_hc_moe_wave_scale_kernel(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate?reinterpret_cast<const void*>(HcMoeHalfWaveScaleKernel):
                   reinterpret_cast<const void*>(HcMoeHalfRegisterEvenKernel);
}
#include "hc-moe-wave-scale-entry.inc"
