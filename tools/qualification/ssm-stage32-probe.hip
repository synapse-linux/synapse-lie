// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse K32 staging qualification.
// The native-output tile, encoded operands and arithmetic body remain shared.
#include <hip/hip_runtime.h>
#include "lie/qwen_ssm_grid.h"
#include "ssm-stage32-probe.h"
#include "ssm-stage32-address.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private K32 staging is qualified only for gfx1151"
#endif
#include "ssm-stage32-preamble.inc"
#include "ssm-stage32-kernel.inc"
#include "ssm-stage32-entry.inc"
