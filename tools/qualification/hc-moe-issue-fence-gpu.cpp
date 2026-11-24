// SPDX-License-Identifier: MIT
// Complete existing HC fixture; only the private entry and timing label differ.
#include "hc-moe-issue-fence-probe.h"
#include <hip/hip_runtime.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#define lie_qualify_hc_moe_wave_scale_kernel lie_qualify_hc_moe_issue_fence_kernel
#include "hc-moe-wave-scale-graph.inc"
#undef lie_qualify_hc_moe_wave_scale_kernel
#define lie_qualify_hc_moe_register_even lie_qualify_hc_moe_issue_fence
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_issue_fence_kernel
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-issue-fence"
#define LIE_HMN_TIMING_FIELD "issue_fence"
#define LIE_HMN_VALIDATE_GRAPH validate_wave_scale_graph
#include "hc-moe-register-even-gpu.cpp"
