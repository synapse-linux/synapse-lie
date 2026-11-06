// SPDX-License-Identifier: MIT
// Gufo contributors; Synapse specialization. See third_party/gufo-NOTICE.
// Integer metadata only; original Q/K/V/softmax/WMMA arithmetic is retained.
#include "attention-uniform-keys.h"
#include "attention-qk-tagged.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private wave-uniform attention is qualified only for gfx1151"
#endif
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Uniform-key qualification requires wave32");
#endif
#define LIE_PRIVATE_ATTN_QK_TAGGED 1
#include "attention-uniform-keys-body.hpp"
#undef LIE_PRIVATE_ATTN_QK_TAGGED
#include "attention-uniform-keys-entry.inc"
