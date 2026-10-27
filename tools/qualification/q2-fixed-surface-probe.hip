// SPDX-License-Identifier: MIT
// Gufo f783fedb-derived native Q2 transport; already-fixed runtime surface only.
#include "q2-fixed-surface-probe.h"
#if !defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) || !LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC
#error "Private fixed-surface qualification capability required"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define RoutedQ2HalfStorageKernel RoutedQ2FixedSurfaceKernel
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef RoutedQ2HalfStorageKernel
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

extern "C" bool lie_qualify_q2_fixed_surface(const lie_qwen_routed_request* r,
    const lie_qwen_routed_bindings* b, void* opaque) {
  lie_qwen_routed_plan p;
  if (!lie_qwen_routed_q2_down_diagnostic_eligible(r) ||
      !lie_qwen_routed_plan_make(r, &p) ||
      !lie_qwen_routed_bindings_valid(r, b))
    return false;
  using namespace lie::qwen_hip::routed;
  const auto stream = static_cast<hipStream_t>(opaque);
  hipLaunchKernelGGL(
      (RoutedQ2FixedSurfaceKernel<WeightType::kQ2_K, 128, 48, 2, false,
                                  false, true, false>),
      dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0, stream,
      b->weights, static_cast<const __half*>(b->input), b->tiles, b->bounds,
      b->rows_out, static_cast<__half*>(b->output_half), b->inverse);
  return hipGetLastError() == hipSuccess;
}
