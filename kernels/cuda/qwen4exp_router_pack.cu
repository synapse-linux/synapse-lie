// SPDX-License-Identifier: MIT
// Packs 512 routed logits and the separate shared-expert logit for the
// existing deterministic LIE MoE top-k selector.
#include "lie/cuda_qwen4exp_router.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cstdio>

namespace {
bool span_valid(lie_cuda_span span, uint64_t bytes) {
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(span.data);
    return ptr && (ptr & 3u) == 0 && bytes <= span.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - ptr;
}
bool overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.data);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b.data);
    return an && bn && (x < y ? y - x < an : x - y < bn);
}
__global__ void pack_router_logits(const float *routed, const float *shared,
                                   float *logits, uint32_t rows) {
    const uint32_t expert = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= rows || expert > LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS) return;
    logits[(uint64_t)row * (LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + 1u) + expert] =
        expert == LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS
            ? shared[row]
            : routed[(uint64_t)row * LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + expert];
}
}

extern "C" lie_status lie_cuda_qwen4exp_router_pack_enqueue(
    lie_cuda_span router_logits, lie_cuda_span shared_logit,
    lie_cuda_span logits, uint32_t rows, void *stream, lie_error *e) {
    const uint64_t routed_bytes = (uint64_t)rows * LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS * 4u;
    const uint64_t shared_bytes = (uint64_t)rows * 4u;
    const uint64_t packed_bytes = (uint64_t)rows *
        (LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + 1u) * 4u;
    if (!rows || rows > 65535u || !stream ||
        !span_valid(router_logits, routed_bytes) ||
        !span_valid(shared_logit, shared_bytes) ||
        !span_valid(logits, packed_bytes) ||
        overlaps(router_logits, routed_bytes, shared_logit, shared_bytes) ||
        overlaps(router_logits, routed_bytes, logits, packed_bytes) ||
        overlaps(shared_logit, shared_bytes, logits, packed_bytes)) {
        if (e) std::snprintf(e->message, sizeof(e->message), "Invalid Qwen4Exp router pack spans");
        return LIE_INVALID;
    }
    const dim3 grid((LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + 128u) / 128u, rows);
    pack_router_logits<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(router_logits.data), static_cast<const float *>(shared_logit.data),
        static_cast<float *>(logits.data), rows);
    const cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                         "Qwen4Exp router pack enqueue failed: %s", cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
