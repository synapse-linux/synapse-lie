// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Retained fixed-bounds IQ2 arithmetic, f783fedb provenance in routed.hpp.
// The only new algorithmic axis omits wholly dead epilogue tiles.
#include "iq2-live-epilogue-probe.h"
#if !defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) || !LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
#error "Private live-epilogue numerical qualification only"
#endif
#if LIE_IQ2_LIVE_EPILOGUE_TILE_ROWS == 64
#if defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
#error "BN64 must retain the selected native compact-commit parent"
#endif
#define RoutedIq2FixedBoundsKernel RoutedIq2LiveEpilogue64Kernel
#define LIE_IQ2_LIVE_ENTRY lie_hip_qwen_iq2_live_epilogue64
#elif LIE_IQ2_LIVE_EPILOGUE_TILE_ROWS == 128
#if !defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) || !LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
#error "BN128 must retain the selected direct-group commit parent"
#endif
#define RoutedIq2FixedBoundsKernel RoutedIq2LiveEpilogue128Kernel
#define LIE_IQ2_LIVE_ENTRY lie_hip_qwen_iq2_live_epilogue128
#else
#error "Only reached BN64 and BN128 exact-shape probes are supported"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

extern "C" bool LIE_IQ2_LIVE_ENTRY(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b,
    void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_iq2_live_epilogue_plan(r, b, &p) ||
        r->tile_rows != LIE_IQ2_LIVE_EPILOGUE_TILE_ROWS)
        return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL(
        (RoutedIq2FixedBoundsKernel<WeightType::kIQ2_XXS, 128,
                                   LIE_IQ2_LIVE_EPILOGUE_TILE_ROWS, 2,
                                   true, false, false, false>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_in, b->rows_out, nullptr, static_cast<float *>(b->output),
        nullptr, r->m, r->k, b->up);
    return !p.last_error_query || hipGetLastError() == hipSuccess;
}
#undef LIE_IQ2_LIVE_ENTRY
#undef RoutedIq2FixedBoundsKernel
