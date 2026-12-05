// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_token_ops.h"
#include "f16_stack.hpp"
#include "router_topk.hpp"

namespace {
constexpr unsigned Rows = 513;
constexpr unsigned Width = 2560;
constexpr unsigned Experts = 512;
constexpr unsigned Selected = 10;
constexpr unsigned Wave = 32;
constexpr unsigned Threads = 256;
constexpr unsigned RowsPerBlock = Threads / Wave;
constexpr unsigned Blocks = (Rows + RowsPerBlock - 1) / RowsPerBlock;

__launch_bounds__(Threads) __global__ void FusedRouter513(const __half* weights, const float* input,
    float* logits, std::int32_t* ids, float* probabilities, unsigned* retired) {
    __shared__ float row_value[RowsPerBlock];
    __shared__ bool last;

    const unsigned lane = threadIdx.x % Wave;
    const unsigned wave = threadIdx.x / Wave;
    const unsigned first = blockIdx.x * RowsPerBlock;
    if (first + wave < Rows) {
        const float sum = lie::qwen_hip::small::F16Stack2560Row(
            weights + std::size_t(first + wave) * Width, input, lane);
        if (!lane)
            row_value[wave] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (unsigned j = 0; j < RowsPerBlock && first + j < Rows; ++j)
            logits[first + j] = row_value[j];

        // Each block publishes its rows before advancing the shared counter.
        // The last block can finish without any block waiting for a peer.
        const unsigned prior = __hip_atomic_fetch_add(
            retired, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last = prior == Blocks - 1;
    }
    __syncthreads();
    if (!last)
        return;

    const unsigned published = __hip_atomic_load(retired, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (published != Blocks)
        __builtin_trap();
    lie::qwen_hip::token_ops::RouterTopKRow<Experts>(logits, Rows, ids, probabilities, Experts, Selected, 0);
    __syncthreads();
    // The executor serializes use of this counter on its stream, including
    // graph launches. Reset only after all consumer lanes have finished.
    if (threadIdx.x == 0)
        __hip_atomic_store(retired, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}

extern "C" bool lie_hip_qwen_router_fused_c1(const void* weights, const float* input, float* output,
    std::int32_t* ids, float* probabilities, std::uint32_t* retired, void* opaque) {
    if (!weights || !input || !output || !ids || !probabilities || !retired ||
        reinterpret_cast<std::uintptr_t>(weights) % 8 || reinterpret_cast<std::uintptr_t>(input) % 16)
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    FusedRouter513<<<Blocks, Threads, 0, stream>>>(static_cast<const __half*>(weights), input,
        output, ids, probabilities, retired);
    return hipGetLastError() == hipSuccess;
}
