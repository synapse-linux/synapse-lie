// SPDX-License-Identifier: MIT
// Host-only bridge to the exact R671/R673 saved specialization. Declaration
// follows iq2_feature_wide.hip; the qualified object's symbol is checked at link.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
#include "lie/hip_qwen_iq2_header_reuse_model.h"
namespace lie::qwen_hip::routed {
// Same canonical twelve-argument ABI, two exact retained specializations.
#define LIE_DECLARE_IQ2_RESIDENT_KERNEL(Name) \
template<int BN> __global__ void Name( \
    const void*, const __half*, const std::int32_t*, const std::int32_t*, \
    const std::int32_t*, const std::int32_t*, const float*, float*, __half*, \
    std::size_t, std::size_t, const void*); \
extern template __global__ void Name<128>( \
    const void*, const __half*, const std::int32_t*, const std::int32_t*, \
    const std::int32_t*, const std::int32_t*, const float*, float*, __half*, \
    std::size_t, std::size_t, const void*);
LIE_DECLARE_IQ2_RESIDENT_KERNEL(RoutedIq2FeatureWideKernel)
LIE_DECLARE_IQ2_RESIDENT_KERNEL(RoutedIq2FeatureHeaderReuseKernel)
#undef LIE_DECLARE_IQ2_RESIDENT_KERNEL
}
extern "C" bool lie_hip_qwen_iq2_header_reuse_resident(void) {
    hipFuncAttributes attributes{};
    // Loading the candidate alone is insufficient: in the ON arm the native
    // wide kernel never executes, so HIP may otherwise leave its module lazy.
    // Query both exact symbols in both arms, without launching either kernel.
    if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(
        lie::qwen_hip::routed::RoutedIq2FeatureWideKernel<128>)) != hipSuccess)
        return false;
    return hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(
        lie::qwen_hip::routed::RoutedIq2FeatureHeaderReuseKernel<128>)) == hipSuccess;
}
