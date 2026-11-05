// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Private numerical mapping; native objects and model selection are untouched.
#include "lie/hip_qwen_vector.h"
#include "../../kernels/hip/qwen_flash/vector_math.hpp"
#include "../../kernels/hip/qwen_flash/q8_native_math.hpp"
#include "q8-subwave-pairs-map.h"
#include "q8-subwave-pairs-binding.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "The private subwave mapping requires the qualified gfx1151 wave32 target"
#endif
namespace lie::qwen_hip::vector {
using namespace vector_math;
// Extracted byte-for-byte from the canonical vector.hip at configuration time.
#include "q8-subwave-pairs-materialize.inc"
__launch_bounds__(32, 1) static __global__
void mul_mat_vec_q8_subwave_pairs(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input, float *__restrict__ output) {
    constexpr int steps = 10;
    constexpr uint32_t ncols_x = 2560;
    static_assert(QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2);
#include "q8-subwave-pairs-body.inc"
}
}
#include "q8-subwave-pairs-entry.inc"
