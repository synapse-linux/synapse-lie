// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Isolated qualification instance; no normal model selector is introduced.
#include "lie/hip_qwen_routed.h"
#include "q2_half_fragment.hpp"
#if !defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) || !LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC
#error "This instance requires the private qualification capability"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define RoutedQ2HalfStorageKernel RoutedQ2HalfFragmentKernel
#include "routed.hpp"
#undef RoutedQ2HalfStorageKernel
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

extern "C" bool lie_hip_qwen_routed_half_fragment(
    const lie_qwen_routed_request* r, const lie_qwen_routed_bindings* b,
    void* opaque) {
  lie_qwen_routed_plan p;
  if (!lie_qwen_routed_q2_down_diagnostic_eligible(r) ||
      !lie_qwen_routed_plan_make(r, &p) ||
      !lie_qwen_routed_bindings_valid(r, b))
    return false;
  using namespace lie::qwen_hip::routed;
  auto stream = static_cast<hipStream_t>(opaque);
  hipLaunchKernelGGL(
      (RoutedQ2HalfFragmentKernel<WeightType::kQ2_K, 128, 48, 2, false,
                                  false, true, false, false, false>),
      dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0, stream,
      b->weights, static_cast<const __half*>(b->input), b->tiles, b->bounds,
      b->rows_out, b->rows_out, nullptr,
      reinterpret_cast<float*>(b->output_half), nullptr, r->m, r->k,
      b->inverse);
  return hipGetLastError() == hipSuccess;
}
