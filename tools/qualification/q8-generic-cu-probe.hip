// SPDX-License-Identifier: MIT
// ggml/Gufo numerical source and notices are retained by exact composition.
// Only the private symbol and CU/WGP compiler mode differ from the native leaf.
#include "q8-generic-cu-probe.h"
#include "lie/qwen_q8_planar.h"
#ifndef LIE_GENERIC_Q8_EXPECT_CUMODE
#define LIE_GENERIC_Q8_EXPECT_CUMODE 1
#endif
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__)
#error "Private generic Q8 mode qualification requires gfx1151"
#endif
#if LIE_GENERIC_Q8_EXPECT_CUMODE == 1
#if !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__
#error "Private generic Q8 candidate requires explicit CU mode"
#endif
#elif LIE_GENERIC_Q8_EXPECT_CUMODE == 0
#if defined(__AMDGCN_CUMODE__) && __AMDGCN_CUMODE__
#error "Private generic Q8 extraction sentinel requires WGP mode"
#endif
#else
#error "Invalid expected generic Q8 compiler mode"
#endif
#endif
#include "q8-generic-cu-declaration.inc"
#include "q8-generic-cu-entry.inc"
