// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse cache-hint qualification.
// Same native two-wave Q8 body and CU execution mode; only weight hints differ.
#include "lie/hip_qwen_vector.h"
#include "../../kernels/hip/qwen_flash/vector_math.hpp"
#include "../../kernels/hip/qwen_flash/q8_native_math.hpp"
#include "q8-weight-cache-hint-probe.h"
#define LIE_Q8_WEIGHT_CACHE_HINT_ENABLED 1
#define LIE_Q8_HINT_DEVICE __device__
#include "q8-weight-cache-hint-loads.h"
#undef LIE_Q8_HINT_DEVICE
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#if !defined(__gfx1151__) || !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__
#error "Private Q8 weight hint requires gfx1151 and the selected CU mode"
#endif
#endif
#if defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) || defined(LIE_QWEN_Q8_K_LOCAL_OWNER) || \
    defined(LIE_QWEN_Q8_K_COMPACT_SCALES) || defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED)
#error "Q8 weight cache hint is one original-AoS load-policy axis"
#endif
namespace lie::qwen_hip::vector {
using namespace vector_math;
#include "q8-native-materialize.inc"
__device__ __forceinline__ int Q8CacheHintWeightWord(const void *codes, int word) {
    return __builtin_bit_cast(int,lie_q8_hint_word_bits(codes,static_cast<unsigned>(word)));
}
__device__ __forceinline__ half Q8CacheHintWeightScale(const void *scale) {
    return __ushort_as_half(lie_q8_hint_scale_bits(scale));
}
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_weight_hint(const block_q8_0 *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#include "q8-weight-cache-hint-body.inc"
#undef LIE_QWEN_Q8_K_PLANAR
}
}
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_weight_cache_hint
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_weight_hint
#include "../../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_ENTRY
