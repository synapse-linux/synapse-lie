// SPDX-License-Identifier: MIT
// Keep the complete selected-parent fixture and its numerical/timing protocol.
// Aliases change only the two private enqueue/getter bindings, not the oracle.
#include "hc-moe-wave-scale-probe.h"
#include <hip/hip_runtime.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "hc-moe-wave-scale-graph.inc"
#define lie_qualify_hc_moe_register_even lie_qualify_hc_moe_wave_scale
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_wave_scale_kernel
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-wave-scale"
#define LIE_HMN_TIMING_FIELD "wave_scale"
#define LIE_HMN_VALIDATE_GRAPH validate_wave_scale_graph
#include "hc-moe-register-even-gpu.cpp"
