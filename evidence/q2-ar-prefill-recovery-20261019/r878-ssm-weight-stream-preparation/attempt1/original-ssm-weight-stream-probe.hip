// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse private cache-policy comparison.
// The generated numerical source retains the selected fixed-grid SSM body.
#include <hip/hip_runtime.h>
#include "lie/qwen_ssm_grid.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__) || (defined(__AMDGCN_CUMODE__) && __AMDGCN_CUMODE__)
#error "Private SSM weight streaming requires the selected gfx1151 WGP mode"
#endif
#endif
#include "ssm-weight-stream-preamble.inc"
#define LIE_SSM_WEIGHT_STREAM_DEVICE __device__ __forceinline__
#include "ssm-weight-stream-loads.hpp"
#undef LIE_SSM_WEIGHT_STREAM_DEVICE
#include "ssm-weight-stream-kernel.inc"
#include "ssm-weight-stream-entry.inc"
