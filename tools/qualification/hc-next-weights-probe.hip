// SPDX-License-Identifier: MIT
// Original Gufo/LIE F32 arithmetic and issue fences; raw coefficient loads only.
#include "../../kernels/hip/qwen_flash/hc_moe_issue_fence.hpp"
#include "hc-next-weights-buffer.hpp"
#include "hc-next-weights-probe.h"
namespace lie::qwen_hip::hc {
__global__ void HcMoeNextWeightsBufferKernel(
    float *res, const __half *expert_out, const float *weights,
    const float *shared_out, const float *gate, std::uint32_t gate_stride,
    std::uint32_t used, const float *inject, std::uint32_t inject_parts,
    const float *gamma, float *norm_scales, std::uint32_t hidden, float eps,
    __half *norm_half, const float *next_inject_w, float *next_inject) {
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_MOE_STAGE_MARK(index) HcMoeIssueFence()
    static_assert(kThreads == 256);
#include "hc-next-weights-body.inc"
#undef LIE_HC_MOE_STAGE_MARK
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
}
extern "C" const void *lie_qualify_hc_moe_next_weights_kernel(bool candidate) {
    using namespace lie::qwen_hip::hc;
    return candidate ? reinterpret_cast<const void *>(HcMoeNextWeightsBufferKernel)
                     : reinterpret_cast<const void *>(HcMoeHalfIssueFenceKernel);
}
#define lie_qualify_hc_moe_wave_scale lie_qualify_hc_moe_next_weights
#define HcMoeHalfWaveScaleKernel HcMoeNextWeightsBufferKernel
#define HcMoeHalfRegisterEvenKernel HcMoeHalfIssueFenceKernel
#include "hc-moe-wave-scale-entry.inc"
#undef HcMoeHalfRegisterEvenKernel
#undef HcMoeHalfWaveScaleKernel
#undef lie_qualify_hc_moe_wave_scale
