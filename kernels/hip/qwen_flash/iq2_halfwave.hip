// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_routed.h"
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
#if !defined(LIE_QWEN_IQ2_HALFWAVE_DIAGNOSTIC) || !LIE_QWEN_IQ2_HALFWAVE_DIAGNOSTIC
#error "This instance is an opt-in synthetic qualification capability"
#endif
extern "C" bool lie_hip_qwen_routed_iq2_halfwave(const lie_qwen_routed_request *r,
                                                 const lie_qwen_routed_bindings *b,
                                                 void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_routed_iq2_halfwave_eligible(r) || !lie_qwen_routed_plan_make(r, &p) ||
        !lie_qwen_routed_bindings_valid(r, b))
        return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL(
        (RoutedIq2FixedBoundsKernel<WeightType::kIQ2_XXS, 128, 128, 2,
                                    true, false, false, true>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_in, b->rows_out, nullptr, static_cast<float *>(b->output),
        nullptr, r->m, r->k, b->up);
    // Match the original IQ2 enqueue contract: its caller queries the last
    // error and waits for completion. Do not add a per-call HIP API here.
    return !p.last_error_query || hipGetLastError() == hipSuccess;
}
