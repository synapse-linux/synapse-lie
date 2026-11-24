// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse execution-mode qualification.
// Exact canonical native two-wave body; only the compiler's CU/WGP mode changes.
#include "lie/hip_qwen_vector.h"
#include "../../kernels/hip/qwen_flash/vector_math.hpp"
#include "../../kernels/hip/qwen_flash/q8_native_math.hpp"
#include "q8-cu-mode-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__) || !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__
#error "Private Q8 CU-mode qualification requires gfx1151 and explicit CU mode"
#endif
#endif
namespace lie::qwen_hip::vector {
using namespace vector_math;
#include "q8-native-materialize.inc"
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_cu_mode(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#include "../../kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
#undef LIE_QWEN_Q8_K_PLANAR
}
}
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_cu_mode
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_cu_mode
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
