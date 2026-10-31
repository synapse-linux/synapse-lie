// SPDX-License-Identifier: MIT
// Host-only residency bridge over the exact retained R659 numerical object.
// The canonical generated declaration prevents a copied/mismatched template ABI.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_q2_reuse4_model.h"
#include "q2-reuse4-map.h"
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "q2-reuse4-generated.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
namespace lie::qwen_hip::routed {
extern template __global__ void RoutedQ2Reuse4Kernel<WeightType::kQ2_K,
    128,48,2,false,false,true,false,false,false,false>(
    const void*,const __half*,const std::int32_t*,const std::int32_t*,
    const std::int32_t*,const std::int32_t*,const float*,float*,__half*,
    std::size_t,std::size_t,const void*,std::uint32_t);
}
extern "C" bool lie_hip_qwen_q2_reuse4_resident(void) {
    using namespace lie::qwen_hip::routed;
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes,reinterpret_cast<const void*>(
        RoutedQ2Reuse4Kernel<WeightType::kQ2_K,128,48,2,
            false,false,true,false,false,false,false>))==hipSuccess;
}
