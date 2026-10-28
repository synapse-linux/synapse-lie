// SPDX-License-Identifier: MIT
// Original Gufo f783fedb decoder/matrix body; packed LDS transport only.
#include "q2-compact-code-stage-probe.h"
#if !defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) || !LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
#error "Private compact-code qualification capability required"
#endif
#include <hip/hip_runtime.h>
#include "q2-compact-code-stage-map.h"
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define RoutedQ2HalfStorageKernel RoutedQ2CompactCodeStageKernel
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef RoutedQ2HalfStorageKernel
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
extern "C" bool lie_qualify_q2_compact_code_stage(
    const lie_qwen_routed_request* r,const lie_qwen_routed_bindings* b,void* opaque) {
    lie_qwen_routed_plan p;
    if(!lie_qwen_routed_q2_down_diagnostic_eligible(r)||
       !lie_qwen_routed_plan_make(r,&p)||!lie_qwen_routed_bindings_valid(r,b))return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL((RoutedQ2CompactCodeStageKernel<WeightType::kQ2_K,
        128,48,2,false,false,true,false>),
        dim3(p.grid.x,p.grid.y,p.grid.z),dim3(p.grid.threads),0,
        static_cast<hipStream_t>(opaque),b->weights,
        static_cast<const __half*>(b->input),b->tiles,b->bounds,
        b->rows_out,b->rows_out,nullptr,reinterpret_cast<float*>(b->output_half),
        nullptr,r->m,r->k,b->inverse);
    return hipGetLastError()==hipSuccess;
}
