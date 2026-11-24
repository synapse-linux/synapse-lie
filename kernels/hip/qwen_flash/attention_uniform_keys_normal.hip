// SPDX-License-Identifier: MIT
// Gufo contributors; Synapse integration. See third_party/gufo-NOTICE.
// R777/R780 integer-state specialization; the existing C17 model owner admits
// ordinary sparse full-chunk prefill only. Native AR/MTP/tails stay elsewhere.
#include "attention-qk-tagged.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Qualified uniform-key attention requires gfx1151"
#endif
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Uniform-key attention requires wave32");
#endif
#define LIE_PRIVATE_ATTN_QK_TAGGED 1
#include "attention-uniform-keys-body.hpp"
#undef LIE_PRIVATE_ATTN_QK_TAGGED
#include "attention_uniform_keys_normal_entry.inc"
