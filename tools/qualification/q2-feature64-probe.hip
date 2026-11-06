// SPDX-License-Identifier: MIT
// Original Gufo-derived Q2_K body; private feature ownership/workgroup axis only.
#if !defined(LIE_Q2_FEATURE64_PRIVATE_QUALIFIER) || !LIE_Q2_FEATURE64_PRIVATE_QUALIFIER
#error "Q2 BM64 is private qualification, not a production dispatch"
#endif
#include "q2-feature64-probe.h"
#include <hip/hip_runtime.h>
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "q2-feature64-generated.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

extern "C" bool lie_qualify_q2_feature64(const lie_qwen_routed_request *r,
                                        const lie_qwen_routed_bindings *b,
                                        void *opaque) {
    lie_qwen_routed_plan p{};
    if (!lie_q2_feature64_plan_make(r, b, &p)) return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL((RoutedQ2Feature64Kernel<WeightType::kQ2_K,
        64, 48, 2, false, false, true, false>),
        dim3(p.grid.x, p.grid.y, p.grid.z), dim3(p.grid.threads), 0,
        static_cast<hipStream_t>(opaque), b->weights,
        static_cast<const __half *>(b->input), b->tiles, b->bounds,
        b->rows_out, b->rows_out, nullptr,
        reinterpret_cast<float *>(b->output_half), nullptr, r->m, r->k, b->inverse);
    return hipGetLastError() == hipSuccess;
}
