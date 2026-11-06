// SPDX-License-Identifier: MIT
// Extraction audit only. Never linked or executed as a measurement control.
#include <hip/hip_runtime.h>
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
extern "C" void lie_qualify_q2_extraction_sentinel(const void *weights,
    const __half *input, const int *tiles, const int *bounds, const int *rows,
    float *output, std::size_t m, std::size_t k, const void *inverse,
    hipStream_t stream) {
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL((RoutedQ2HalfStorageKernel<WeightType::kQ2_K,
        128, 48, 2, false, false, true, false>), dim3(20, 1), dim3(256), 0,
        stream, weights, input, tiles, bounds, rows, rows, nullptr,
        output, nullptr, m, k, inverse);
}
