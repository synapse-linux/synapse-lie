// SPDX-License-Identifier: MIT
// Reuse the qualified full arrays/FP64/changed-input graph protocol.
#define LIE_HMN_REGISTER_EVEN_FIXTURE 1
#define LIE_HMN_FIXED_WIDTH_FIXTURE 1
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-fixed-width"
#define LIE_HMN_TIMING_FIELD "fixed_width"
#define lie_qualify_hc_moe_register_even lie_qualify_hc_moe_fixed_width
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_fixed_width_kernel
#include "hc-moe-next-gpu.cpp"
