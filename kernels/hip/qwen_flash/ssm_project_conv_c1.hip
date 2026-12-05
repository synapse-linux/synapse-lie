// SPDX-License-Identifier: MIT
// Reuse the qualified Q8 CU-mode weight-hint kernel's exact dot and reduction.
#include "lie/hip_qwen_ssm_project_conv.h"
#include "vector_math.hpp"
#include "q8_native_math.hpp"
#include "ssm_conv4.hpp"
#define LIE_Q8_WEIGHT_CACHE_HINT_ENABLED 1
#define LIE_Q8_HINT_DEVICE __device__
#include "q8-weight-cache-hint-loads.h"
#undef LIE_Q8_HINT_DEVICE
#if defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__gfx1151__) || !defined(__AMDGCN_CUMODE__) || !__AMDGCN_CUMODE__)
#error "The control's CU mode and target are required"
#endif

namespace lie::qwen_hip::vector {
using namespace vector_math;
#include "q8-native-materialize.inc"

__device__ __forceinline__ int Q8CacheHintWeightWord(const void* codes, int word) {
    return __builtin_bit_cast(int, lie_q8_hint_word_bits(codes, static_cast<unsigned>(word)));
}

__device__ __forceinline__ half Q8CacheHintWeightScale(const void* scale) {
    return __ushort_as_half(lie_q8_hint_scale_bits(scale));
}

constexpr unsigned kChannels = 10240;

__launch_bounds__(64, 1) static __global__ void Q8SsmProjectConvC1(
        const block_q8_0* __restrict__ weights, const block_q8_1* __restrict__ input,
        float* __restrict__ output, const float* __restrict__ conv_weights,
        float* __restrict__ history, float* __restrict__ convolved) {
#define LIE_QWEN_Q8_K_PLANAR 0
#define LIE_QWEN_Q8_SSM_CONV_EPILOGUE 1
#include "q8-weight-cache-hint-body.inc"
#undef LIE_QWEN_Q8_SSM_CONV_EPILOGUE
#undef LIE_QWEN_Q8_K_PLANAR
}
}

extern "C" bool lie_hip_qwen_ssm_project_conv_c1(
        const lie_qwen_ssm_project_conv_binding* binding,
        const lie_qwen_dense_request* request, void* stream) {
    lie_qwen_vector_plan plan{};
    if (!lie_qwen_ssm_project_conv_bind(binding, request, &plan))
        return false;
    using namespace lie::qwen_hip::vector;
    const auto& projection = binding->projection;
    hipLaunchKernelGGL(Q8SsmProjectConvC1, dim3(plan.grid_x), dim3(plan.threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const block_q8_0*>(projection.weights),
        static_cast<const block_q8_1*>(projection.input),
        projection.output, binding->taps, binding->history, binding->convolved);
    return hipGetLastError() == hipSuccess;
}
