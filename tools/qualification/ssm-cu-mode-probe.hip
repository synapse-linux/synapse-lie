// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse execution-mode qualification.
// Exact selected grid4 numerical body; compiler CU mode applies to this TU only.
#include <hip/hip_runtime.h>
#include "lie/qwen_ssm_grid.h"
#include "ssm-cu-mode-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__) || !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__
#error "Private SSM CU-mode qualification requires gfx1151 and explicit CU mode"
#endif
#endif
#include "ssm-cu-mode-preamble.inc"
#include "ssm-cu-mode-kernel.inc"
#include "ssm-cu-mode-entry.inc"
