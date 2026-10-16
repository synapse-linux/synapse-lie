// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_token_ops.h"
#include "router_moe.hpp"
namespace {
using namespace lie::qwen_hip::token_ops;
}
extern "C" bool lie_hip_qwen_router(const float *logits, uint32_t stride, int32_t *ids,
                                    float *weights, uint32_t rows, uint32_t experts, uint32_t used,
                                    void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.stride = stride;
    s.experts = experts;
    s.used = used;
    lie_qwen_token_plan p;
    if (!logits || !ids || !weights || !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_ROUTER, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    if (p.max_experts == 512) {
        hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(p.grid.x), dim3(p.grid.threads), 0, stream,
                           logits, stride, ids, weights, experts, used);
    } else {
        hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(p.grid.x), dim3(p.grid.threads), 0,
                           stream, logits, stride, ids, weights, experts, used);
    }
    return true;
}
extern "C" bool lie_hip_qwen_expert_counts(const int32_t *ids, uint32_t *counts, uint32_t rows,
                                           uint32_t experts, uint32_t used, void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.experts = experts;
    s.used = used;
    lie_qwen_token_plan p;
    if (!ids || !counts || !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_EXPERT_COUNTS, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    (void)hipMemsetAsync(counts, 0, p.count_bytes, stream);
    hipLaunchKernelGGL(ExpertCountsKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream, ids,
                       counts, p.slots);
    return true;
}
extern "C" bool lie_hip_qwen_moe_epilogue(lie_qwen_token_operation op, const void *experts,
                                          const float *weights, const float *shared,
                                          const float *gate, uint32_t stride, float *out,
                                          uint32_t rows, uint32_t used, uint32_t dim,
                                          void *opaque) {
    if (op != LIE_QWEN_TOKEN_MOE_SCALAR && op != LIE_QWEN_TOKEN_MOE_VEC4 &&
        op != LIE_QWEN_TOKEN_MOE_HALF)
        return false;
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.used = used;
    s.width = dim;
    s.stride = stride;
    lie_qwen_token_plan p;
    if (!experts || !weights || !shared || !gate || !out || !lie_qwen_token_plan_make(op, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    const dim3 grid(p.grid.x, p.grid.y), threads(p.grid.threads);
    switch (p.operation) {
    case LIE_QWEN_TOKEN_MOE_SCALAR:
        hipLaunchKernelGGL(MoeEpilogueKernel, grid, threads, 0, stream,
                           static_cast<const float *>(experts), weights, shared, gate, stride, out,
                           used, dim);
        break;
    case LIE_QWEN_TOKEN_MOE_VEC4:
        hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>, grid, threads, 0, stream,
                           static_cast<const float *>(experts), weights, shared, gate, stride, out,
                           used, dim);
        break;
    case LIE_QWEN_TOKEN_MOE_HALF:
        hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>, grid, threads, 0, stream,
                           static_cast<const __half *>(experts), weights, shared, gate, stride, out,
                           used, dim);
        break;
    default:
        return false;
    }
    return true;
}
