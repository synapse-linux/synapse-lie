// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same original group-owned compact commit and fixed body, isolated BN64
// instance, qualified in R319. Source/provenance: kernels/hip/qwen_flash/routed.hpp, f783fedb.
#include "lie/qwen_iq2_commit.h"
#if !defined(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC) || !LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC
#error "Internal BN64 model comparison only"
#endif
#if !defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) || !LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
#error "BN64 comparison requires the qualified direct-group commit body"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define RoutedIq2FixedBoundsKernel RoutedIq2NarrowDirectCommitKernel
#include "routed.hpp"
#undef RoutedIq2FixedBoundsKernel
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
extern "C" bool lie_hip_qwen_routed_iq2_narrow_commit(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_iq2_narrow_commit_plan(r, b, &p))
        return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL(
        (RoutedIq2NarrowDirectCommitKernel<WeightType::kIQ2_XXS, 128, 64, 2,
                                          true, false, false, false>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_in, b->rows_out, nullptr, static_cast<float *>(b->output),
        nullptr, r->m, r->k, b->up);
    // Retain native deferred error/completion semantics.
    return !p.last_error_query || hipGetLastError() == hipSuccess;
}
