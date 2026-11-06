// SPDX-License-Identifier: MIT
// ggml/Gufo numerical source and notices are retained by exact composition.
// Only the private symbol and CU/WGP compiler mode differ from the native leaf.
#include "q8-generic-cu-probe.h"
#include "lie/qwen_q8_planar.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__) || !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__
#error "Private generic Q8 CU qualification requires gfx1151 and explicit CU mode"
#endif
#endif
#include "q8-generic-cu-declaration.inc"
#include "q8-generic-cu-entry.inc"
