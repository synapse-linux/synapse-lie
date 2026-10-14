/* SPDX-License-Identifier: MIT */
/* Isolated selected-IQ2 numerical prototype; the owned C17 caller remains separate. */
#include "qwen_routed_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "ggml-common.h"

namespace glm53_qwen_routed_live {
enum class WeightType : std::uint32_t {
    kQ5_1=7,kQ8_0=8,kQ2_K=10,kQ4_K=12,kQ5_K=13,kIQ2_XXS=16
};
__device__ __forceinline__ float SigmoidF(float x) {
    return 1.0F/(1.0F+__expf(-x));
}
__device__ __forceinline__ float SiluF(float x) {return x*SigmoidF(x);}
#include "helpers.inc"
#define LIE_GLM53_IQ2_LIVE_TILES_BODY 1
#include "qwen_routed_body.hip.inc"
}

extern "C" void lie_glm53_iq2_live_tiles_launch(
    void *opaque,const lie_glm53_routed_plan *plan,const void *gate,
    const void *up,const __half *input,const std::int32_t *tiles,
    const std::int32_t *bounds,const std::int32_t *tokens,
    const std::int32_t *slots,float *out) {
    auto stream=static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL((glm53_qwen_routed_live::RoutedF16GEMMKernel<
        glm53_qwen_routed_live::WeightType::kIQ2_XXS,128,128,2,
        true,false,false,false,8,false>),
        dim3((plan->ff+63)/64,plan->pair_capacity),dim3(256),0,stream,
        gate,input,tiles,bounds,tokens,slots,nullptr,out,nullptr,
        plan->ff,plan->hidden,up);
}
