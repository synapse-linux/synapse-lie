// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original f783fedb-derived Q2 arithmetic; only CTA coordinates are permuted.
#if !defined(LIE_Q2_GRID4_PRIVATE_QUALIFIER) || !LIE_Q2_GRID4_PRIVATE_QUALIFIER
#error "The Q2 grid permutation is private qualification, not normal dispatch"
#endif
#if defined(LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC) || \
    defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) || \
    defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) || \
    defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) || \
    defined(LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) || \
    defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC)
#error "Do not combine the private grid permutation with another Q2 axis"
#endif
#include "q2-grid4-probe.h"
#include "q2-grid4-map.h"
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "q2-grid4-generated.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
#include "q2-grid4-entry.inc"
extern "C" bool lie_qualify_q2_grid4(const lie_qwen_routed_request *r,
                                     const lie_qwen_routed_bindings *b,
                                     void *opaque) {
    return lie_q2_grid4_entry(r, b, opaque,
        [](const auto &request, const auto &bindings, const auto &plan, void *s) {
            using namespace lie::qwen_hip::routed;
            hipLaunchKernelGGL((RoutedQ2Grid4Kernel<WeightType::kQ2_K,
                128,48,2,false,false,true,false>),
                dim3(plan.grid.x,plan.grid.y,plan.grid.z),dim3(plan.grid.threads),0,
                static_cast<hipStream_t>(s),bindings.weights,
                static_cast<const __half *>(bindings.input),bindings.tiles,
                bindings.bounds,bindings.rows_out,bindings.rows_out,nullptr,
                reinterpret_cast<float *>(bindings.output_half),nullptr,
                request.m,request.k,bindings.inverse,request.tiles);
            return hipGetLastError()==hipSuccess;
        });
}
