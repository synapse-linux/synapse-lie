// SPDX-License-Identifier: MIT
// Complete selected native module plus one private transport-only entry.
#include "../../kernels/hip/qwen_flash/vector.hip"
#include "../../kernels/hip/qwen_flash/q8_local_owner.hpp"
#include "q8-local-owner-probe.h"
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_local_owner
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_local_owner
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
