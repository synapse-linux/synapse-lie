// SPDX-License-Identifier: MIT
// The qualifier and shared model compile the same entry and numerical body.
#include "q2-fixed-surface-probe.h"
#define lie_hip_qwen_routed_fixed_surface lie_qualify_q2_fixed_surface
#include "../../kernels/hip/qwen_flash/q2_fixed_surface.hip"
#undef lie_hip_qwen_routed_fixed_surface
