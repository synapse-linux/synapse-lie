// SPDX-License-Identifier: MIT
// Private original-byte address transport; no model registration or conversion.
#ifndef LIE_QUALIFICATION_Q8_AR_WEIGHT_BUFFER_HPP
#define LIE_QUALIFICATION_Q8_AR_WEIGHT_BUFFER_HPP
#include "q8-ar-weight-loads.hpp"
#include "q8-ar-weight-address.h"
namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_weight_buffer(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#define LIE_QWEN_Q8_K_WEIGHT_BUFFER 1
#include "../../kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
#undef LIE_QWEN_Q8_K_WEIGHT_BUFFER
#undef LIE_QWEN_Q8_K_PLANAR
}
}
#endif
