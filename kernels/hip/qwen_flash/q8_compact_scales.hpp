// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Private one-output/two-wave instance: lossless unique half-scale transport.
// Included only by the component probe, not by normal bench/server sources.
namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_compact_scales(const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input,float* __restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#define LIE_QWEN_Q8_K_COMPACT_SCALES 1
#include "q8_k_cooperative_body.inc"
#undef LIE_QWEN_Q8_K_COMPACT_SCALES
#undef LIE_QWEN_Q8_K_PLANAR
}
}
