// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same f783fedb-derived arithmetic. Only original-code transport changes.
#include "lie/hip_qwen_q2_code_address.h"
#if LIE_QWEN_Q2_CODE_ADDRESS_MODE == 1
#define RoutedQ2HalfStorageKernel RoutedQ2CodeGlobal32Kernel
#define LIE_Q2_CODE_ENTRY lie_hip_qwen_routed_q2_code_global32
#elif LIE_QWEN_Q2_CODE_ADDRESS_MODE == 2
#define RoutedQ2HalfStorageKernel RoutedQ2CodeBuffer128Kernel
#define LIE_Q2_CODE_ENTRY lie_hip_qwen_routed_q2_code_buffer128
#else
#error "Explicit global32 or buffer128 code transport is required"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

extern "C" bool LIE_Q2_CODE_ENTRY(const lie_qwen_routed_request *r,
                                 const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_routed_q2_down_diagnostic_eligible(r) ||
        !lie_qwen_routed_plan_make(r, &p) || !lie_qwen_routed_bindings_valid(r, b) ||
        (reinterpret_cast<uintptr_t>(b->weights) & 3u))
        return false;
    using namespace lie::qwen_hip::routed;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(
        (RoutedQ2HalfStorageKernel<WeightType::kQ2_K,128,48,2,false,false,true>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0, stream,
        b->weights, static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_out, b->rows_out, nullptr, reinterpret_cast<float *>(b->output_half),
        nullptr, r->m, r->k, b->inverse);
    return hipGetLastError() == hipSuccess;
}
#if defined(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC
static_assert(LIE_QWEN_Q2_CODE_ADDRESS_MODE == 1);
extern "C" bool lie_hip_qwen_q2_code_global32_resident(void) {
    using namespace lie::qwen_hip::routed;
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes,
        reinterpret_cast<const void *>(
            RoutedQ2HalfStorageKernel<WeightType::kQ2_K,128,48,2,false,false,true>))
        == hipSuccess;
}
#endif
#undef RoutedQ2HalfStorageKernel
#undef LIE_Q2_CODE_ENTRY
