// SPDX-License-Identifier: MIT
// Original Gufo f783fedb Q2 body and LIE epilogue; only token tile width differs.
// Keep the selected native object separate: adding a kernel to its module can
// move shared lookup tables and change old PC-relative instruction immediates.
#if !defined(LIE_Q2_TILE32_PRIVATE_QUALIFIER) || !LIE_Q2_TILE32_PRIVATE_QUALIFIER
#error "Q2 BN32 is an isolated qualification capability, not a normal route"
#endif
#include <hip/hip_runtime.h>
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
#include "q2-tile32-map.h"
#include "q2-tile32-probe.h"
extern "C" bool lie_qualify_q2_tile32(const lie_qwen_routed_request *r,
                                     const lie_qwen_routed_bindings *b,
                                     void *opaque) {
    lie_qwen_routed_plan p{};
    if (!lie_q2_tile32_plan_make(r, b, &p)) return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL((RoutedQ2HalfStorageKernel<WeightType::kQ2_K,
        128, 32, 2, false, false, true, false>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_out, b->rows_out, nullptr,
        reinterpret_cast<float *>(b->output_half), nullptr, r->m, r->k, b->inverse);
    return hipGetLastError() == hipSuccess;
}
