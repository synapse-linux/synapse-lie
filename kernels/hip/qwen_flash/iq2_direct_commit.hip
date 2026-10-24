// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original group-owned compact store from the preserved Gufo-derived producer;
// see experiments/q2-iq2-slice-commit-control.inc and third_party/gufo-NOTICE.
#include "lie/hip_qwen_routed.h"
#include "lie/qwen_iq2_commit.h"
#if !defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) || !LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
#error "This instance requires the qualified direct-group delivery body"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define RoutedIq2FixedBoundsKernel RoutedIq2DirectCommitKernel
#include "routed.hpp"
#undef RoutedIq2FixedBoundsKernel
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
extern "C" bool lie_hip_qwen_routed_iq2_direct_commit(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_iq2_commit_plan(r, b, &p))
        return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL(
        (RoutedIq2DirectCommitKernel<WeightType::kIQ2_XXS, 128, 128, 2,
                                     true, false, false, false>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_in, b->rows_out, nullptr, static_cast<float *>(b->output),
        nullptr, r->m, r->k, b->up);
    // Native IQ2 defers the last-error query and completion to its caller.
    return !p.last_error_query || hipGetLastError() == hipSuccess;
}
