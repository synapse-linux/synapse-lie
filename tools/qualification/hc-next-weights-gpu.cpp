// SPDX-License-Identifier: MIT
// Same complete HC arrays, FP64 oracle and graph checks; original F32 weights.
#include <hip/hip_runtime.h>
#include "hc-next-weights-probe.h"
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#define lie_qualify_hc_moe_wave_scale_kernel lie_qualify_hc_moe_next_weights_kernel
#include "hc-moe-wave-scale-graph.inc"
#undef lie_qualify_hc_moe_wave_scale_kernel
#define lie_qualify_hc_moe_register_even lie_qualify_hc_moe_next_weights
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_next_weights_kernel
#define LIE_HMN_FIXTURE_OPERATOR "hc-next-weights"
#define LIE_HMN_TIMING_FIELD "next_weights"
#define LIE_HMN_VALIDATE_GRAPH validate_wave_scale_graph
#include "hc-moe-register-even-gpu.cpp"
