// SPDX-License-Identifier: MIT
// Retain all selected parent definitions; add only private instrumentation.
#include "../../kernels/hip/qwen_flash/hc_moe_register_even.hpp"
#include "hc-moe-stage-probe.h"
namespace lie::qwen_hip::hc {
#include "kernel-stage-mark.hpp"
__global__ void HcMoeHalfStageKernel(
    float* res,const __half* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,
    std::uint32_t used,const float* inject,std::uint32_t inject_parts,
    const float* gamma,float* norm_scales,std::uint32_t hidden,float eps,
    __half* norm_half,const float* next_inject_w,float* next_inject,
    uint64_t* stamps){
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_MOE_STAGE_MARK(index) KernelStageMark<LIE_HMS_MARKS,true>(stamps,index)
#include "../../kernels/hip/qwen_flash/hc_moe_half_body.inc"
#undef LIE_HC_MOE_STAGE_MARK
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
__launch_bounds__(32) __global__ void HcMoeClockScaleKernel(
    uint64_t* __restrict__ samples,uint32_t iterations){
#include "clock-scale-body.inc"
}
}
extern "C" const void* lie_qualify_hc_moe_stages_kernel(bool instrumented){
 using namespace lie::qwen_hip::hc;
 return instrumented?reinterpret_cast<const void*>(HcMoeHalfStageKernel)
                    :reinterpret_cast<const void*>(HcMoeHalfRegisterEvenKernel);
}
#include "hc-moe-clock-entry.inc"
#include "hc-moe-stage-entry.inc"
