// SPDX-License-Identifier: MIT
// Preserve the complete R438 module and add only the publication-mask variant.
#include "q8-compact-scales-probe.hip"
#include "../../kernels/hip/qwen_flash/q8_scale_publication.hpp"
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_scale_publication
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_scale_publication
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
