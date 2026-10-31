// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private LDS transport instance; native vector body and model caller unchanged.
#include "../../kernels/hip/qwen_flash/vector.hip"
#include "q8-k-paired-transport-probe.h"
#if defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) || defined(LIE_QWEN_Q8_K_LOCAL_OWNER) || \
    defined(LIE_QWEN_Q8_K_COMPACT_SCALES) || defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED)
#error "Paired transport is one native-AoS LDS layout axis"
#endif
namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_paired_transport(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
  static_assert(sizeof(float2)==8 && alignof(float2)==8);
#define LIE_QWEN_Q8_K_PLANAR 0
#include "q8-k-paired-transport-body.inc"
#undef LIE_QWEN_Q8_K_PLANAR
}
}
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_k_paired_transport
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_paired_transport
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
