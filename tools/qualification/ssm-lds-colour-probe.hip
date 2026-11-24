// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private K32-dependent LDS address colour;original numerical values and order.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-lds-colour-probe.h"
#include "ssm-lds-colour-layout.h"

namespace lie::qwen_hip::f16_projection {
namespace {
#include "../../kernels/hip/qwen_flash/ssm_lds_layout_kernel.inc"
}
}
#include "ssm-lds-colour-entry.inc"
