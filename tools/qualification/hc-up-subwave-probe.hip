// SPDX-License-Identifier: MIT
// Gufo contributors; Synapse adaptations. Original HC scalar up/mix source
// and its MIT provenance are retained with the R716 preparation receipt.
// This private probe does not add a normal or original-model caller.
#include <hip/hip_runtime.h>
#include "scalar.hpp"
#include "hc-up-subwave-map.h"
namespace gufo::models::qwen38_flash_next::rocm {
using lie::qwen_hip::scalar::SigmoidF;
using lie::qwen_hip::scalar::WaveSum;
#if defined(LIE_HCU_IMPORTED_CONTROL) && LIE_HCU_IMPORTED_CONTROL
template<bool kWitness>
__global__ void HcScalarUpMixKernel(const __half*, const float*, const float*,
    const float*, float*, float*, float*);
extern template __global__ void HcScalarUpMixKernel<false>(const __half*, const float*,
    const float*, const float*, float*, float*, float*);
extern template __global__ void HcScalarUpMixKernel<true>(const __half*, const float*,
    const float*, const float*, float*, float*, float*);
void HcScalarUpMix(const __half*, const float*, const float*, const float*,
    float*, float*, hipStream_t, float*);
#else
#include "hc-up-scalar-parent.inc"
#endif
#include "hc-up-subwave-candidate.inc"
}

extern "C" const void* lie_qualify_hcu_function(unsigned candidate, bool witness) {
    using namespace gufo::models::qwen38_flash_next::rocm;
    if (candidate > 1U) return nullptr;
    if (candidate) return witness ? reinterpret_cast<const void*>(HcSubwaveUpMixKernel<true>)
                                 : reinterpret_cast<const void*>(HcSubwaveUpMixKernel<false>);
    return witness ? reinterpret_cast<const void*>(HcScalarUpMixKernel<true>)
                   : reinterpret_cast<const void*>(HcScalarUpMixKernel<false>);
}

// Fixed launch geometry for future synthetic qualification only. Actual
// span/refusal recording and GPU numerics remain a separate pending gate.
extern "C" bool lie_qualify_hcu_subwave(unsigned candidate, const void* weights,
    const float* low, const float* normalized, const float* inject_weights,
    float* mixed, float* inject, float* gates, void* queue) {
    using namespace gufo::models::qwen38_flash_next::rocm;
    if (candidate > 1U || !weights || !low || !normalized || !mixed ||
        (inject_weights && !inject)) return false;
    const auto* w = static_cast<const __half*>(weights);
    const auto stream = static_cast<hipStream_t>(queue);
    if (!candidate) {
        HcScalarUpMix(w, low, normalized, inject_weights, mixed, inject, stream, gates);
    } else if (gates) {
        hipLaunchKernelGGL((HcSubwaveUpMixKernel<true>), dim3(160), dim3(256), 0,
            stream, w, low, normalized, inject_weights, mixed, inject, gates);
    } else {
        hipLaunchKernelGGL((HcSubwaveUpMixKernel<false>), dim3(160), dim3(256), 0,
            stream, w, low, normalized, inject_weights, mixed, inject, nullptr);
    }
    return hipGetLastError() == hipSuccess;
}
