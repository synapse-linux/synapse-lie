// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Matched full-native-ABI address-only variants; no precision/layout change.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-q8-native-address-probe.h"
#include "ssm-q8-native-offset.h"
#include "ssm-q8-buffer-load.hpp"

namespace lie::qwen_hip::f16_projection {
namespace {
#include "../../kernels/hip/qwen_flash/ssm_q8_address_kernel.inc"
}
}
#include "ssm-q8-native-address-entry.inc"
