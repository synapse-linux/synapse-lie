// SPDX-License-Identifier: MIT
// Reuse the complete native module and existing checked borrowed-span entry.
#include "../../kernels/hip/qwen_flash/vector.hip"
#include "q8-ar-weight-buffer.hpp"
#include "q8-compact-scales-binding.h"
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_ar_weight_buffer
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_weight_buffer
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
