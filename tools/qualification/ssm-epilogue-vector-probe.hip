// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse epilogue scheduling qualification.
// Preserve the complete canonical numerical body and borrowed argument frame.
#include <hip/hip_runtime.h>
#include "lie/qwen_ssm_grid.h"
#include "ssm-epilogue-vector-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private SSM epilogue qualification requires gfx1151"
#endif
#include "ssm-epilogue-vector-preamble.inc"
#include "ssm-epilogue-vector-kernel.inc"
#include "ssm-epilogue-vector-entry.inc"
