// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Isolated opt-in instance of the shared numerical template. Keep the actual
// selected parent object intact; do not emit unrelated header-defined kernels.
#include "lie/hip_qwen_routed.h"
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
#if !defined(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC) || !LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC
#error "This instance is an opt-in synthetic qualification capability"
#endif
extern "C" bool lie_hip_qwen_routed_live_act(const lie_qwen_routed_request *r,
                                              const lie_qwen_routed_bindings *b,
                                              void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_routed_q2_down_diagnostic_eligible(r) || !lie_qwen_routed_plan_make(r, &p) ||
        !lie_qwen_routed_bindings_valid(r, b))
        return false;
    using namespace lie::qwen_hip::routed;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(
        (RoutedQ2HalfStorageKernel<WeightType::kQ2_K, 128, 48, 2, false, false, true,
                                   false, false, true>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0, stream,
        b->weights, static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_out, b->rows_out, nullptr, reinterpret_cast<float *>(b->output_half),
        nullptr, r->m, r->k, b->inverse);
    return hipGetLastError() == hipSuccess;
}
