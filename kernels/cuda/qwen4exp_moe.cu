// SPDX-License-Identifier: MIT
// Qwen4Exp shared SwiGLU and routed/shared down combination.
#include "cuda_qwen4exp_moe_internal.h"
#include "experts.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {
__global__ void shared_swiglu(const float *gate, const float *up,
                              __nv_bfloat16 *output, uint64_t elements,
                              float limit) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    output[i] = __float2bfloat16_rn(swiglu(gate[i], up[i], limit));
}

template<typename T>
__global__ void pack_shared_down(const T *shared,
                                 T *expert_outputs,
                                 uint32_t rows) {
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= 2560u) return;
    expert_outputs[((uint64_t)row * 11u + 10u) * 2560u + col] =
        shared[(uint64_t)row * 2560u + col];
}

bool span_valid(lie_cuda_span span, uint64_t bytes, unsigned alignment) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(span.data);
    return p && p % alignment == 0 && bytes <= span.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}
bool overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.data);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b.data);
    return an && bn && (x < y ? y - x < an : x - y < bn);
}
lie_status invalid(lie_error *e, const char *message) {
    if (e) std::snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
lie_status result(cudaError_t status, lie_error *e, const char *operation) {
    if (status == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "%s: %s",
                         operation, cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_moe_swiglu_enqueue(
    lie_cuda_span gate, lie_cuda_span up, lie_cuda_span output,
    uint32_t rows, uint32_t width, float limit, void *stream, lie_error *e) {
    const uint64_t elements = (uint64_t)rows * width;
    if (!rows || rows > 65535u || !width || width > 65535u || !stream ||
        !std::isfinite(limit) || limit < 0.f ||
        elements > SIZE_MAX / 4u || elements > SIZE_MAX / 2u ||
        !span_valid(gate, elements * 4u, 4u) || !span_valid(up, elements * 4u, 4u) ||
        !span_valid(output, elements * 2u, 2u) ||
        overlaps(gate, elements * 4u, up, elements * 4u) ||
        overlaps(gate, elements * 4u, output, elements * 2u) ||
        overlaps(up, elements * 4u, output, elements * 2u))
        return invalid(e, "Invalid Qwen4Exp shared SwiGLU spans or geometry");
    const uint32_t blocks = (uint32_t)((elements + 255u) / 256u);
    shared_swiglu<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(gate.data), static_cast<const float *>(up.data),
        static_cast<__nv_bfloat16 *>(output.data), elements, limit);
    return result(cudaGetLastError(), e, "Qwen4Exp shared SwiGLU enqueue failed");
}

extern "C" lie_status lie_cuda_qwen4exp_moe_pack_shared_enqueue(
    lie_cuda_span shared, lie_cuda_span expert_outputs,
    uint32_t rows, uint32_t output_f32, void *stream, lie_error *e) {
    const unsigned element_bytes=output_f32?4u:2u;
    const uint64_t shared_bytes = (uint64_t)rows * 2560u * element_bytes;
    const uint64_t output_bytes = (uint64_t)rows * 11u * 2560u * element_bytes;
    if (!rows || rows > 65535u / 11u || !stream || output_f32>1u ||
        !span_valid(shared, shared_bytes, element_bytes) ||
        !span_valid(expert_outputs, output_bytes, element_bytes) ||
        overlaps(shared, shared_bytes, expert_outputs, output_bytes))
        return invalid(e, "Invalid Qwen4Exp shared down-pack spans or geometry");
    const dim3 grid((2560u + 127u) / 128u, rows);
    if(output_f32)
        pack_shared_down<<<grid,128,0,static_cast<cudaStream_t>(stream)>>>(
            static_cast<const float *>(shared.data),
            static_cast<float *>(expert_outputs.data),rows);
    else
        pack_shared_down<<<grid,128,0,static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16 *>(shared.data),
            static_cast<__nv_bfloat16 *>(expert_outputs.data),rows);
    return result(cudaGetLastError(), e, "Qwen4Exp shared down-pack enqueue failed");
}
