// SPDX-License-Identifier: MIT
// Exact shared HC full-array fixture; matched current issue-fence control.
#include "hc-moe-balanced-probe.h"
#include <hip/hip_runtime.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#define lie_qualify_hc_moe_wave_scale_kernel lie_qualify_hc_moe_balanced_kernel
#include "hc-moe-wave-scale-graph.inc"
#undef lie_qualify_hc_moe_wave_scale_kernel
#define lie_qualify_hc_moe_register_even lie_qualify_hc_moe_balanced
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_balanced_kernel
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-balanced-prepare"
#define LIE_HMN_TIMING_FIELD "balanced_prepare"
#define LIE_HMN_VALIDATE_GRAPH validate_wave_scale_graph
#include "hc-moe-register-even-gpu.cpp"
