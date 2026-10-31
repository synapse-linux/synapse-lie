// SPDX-License-Identifier: MIT
// Host-only bridge to the exact R671/R673 saved specialization. Declaration
// follows iq2_feature_wide.hip; the qualified object's symbol is checked at link.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
#include "lie/hip_qwen_iq2_header_reuse_model.h"
namespace lie::qwen_hip::routed {
template<int BN>
__global__ void RoutedIq2FeatureHeaderReuseKernel(
    const void*, const __half*, const std::int32_t*, const std::int32_t*,
    const std::int32_t*, const std::int32_t*, const float*, float*, __half*,
    std::size_t, std::size_t, const void*);
extern template __global__ void RoutedIq2FeatureHeaderReuseKernel<128>(
    const void*, const __half*, const std::int32_t*, const std::int32_t*,
    const std::int32_t*, const std::int32_t*, const float*, float*, __half*,
    std::size_t, std::size_t, const void*);
}
extern "C" bool lie_hip_qwen_iq2_header_reuse_resident(void) {
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(
        lie::qwen_hip::routed::RoutedIq2FeatureHeaderReuseKernel<128>)) == hipSuccess;
}
