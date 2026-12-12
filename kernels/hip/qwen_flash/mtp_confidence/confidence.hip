// SPDX-License-Identifier: MIT
// Copyright (c) 2026 gufo contributors
// Adapted from gufo-org/gufo 4e65a596212dcc9e19c7918fc7c02923432e6202,
// src/families/qwen/qwen4exp_engine/rocm/kernels_moe.hip.cpp, ArgmaxConfidenceKernel.
// See third_party/gufo/LICENSE. G01 uses a separate output buffer, checks the
// local index and records the expected physical token alongside the probability.
#include "confidence.h"
#include "lie/qwen_mtp_vocab.h"
#include <hip/hip_runtime.h>

namespace {
constexpr uint32_t prefix = LIE_QWEN_MTP_DRAFT_PREFIX;
constexpr uint32_t small = prefix + LIE_QWEN_MTP_DRAFT_TABLE;
constexpr uint32_t full = 248320;

__launch_bounds__(1024) __global__
void DraftConfidence(const float *logits, const int32_t *winner,
                     uint32_t rows, const int32_t *table, uint32_t *result) {
    __shared__ float partial[32];
    const uint32_t id = static_cast<uint32_t>(*winner);
    const float top = id < rows ? logits[id] : -INFINITY;
    float sum = 0.0F;
    constexpr uint32_t batch = 16;
    uint32_t i = threadIdx.x;
    for (; i + (batch - 1) * blockDim.x < rows; i += batch * blockDim.x) {
        float values[batch];
#pragma unroll
        for (uint32_t j = 0; j < batch; ++j)
            values[j] = logits[i + j * blockDim.x];
#pragma unroll
        for (uint32_t j = 0; j < batch; ++j)
            if (isfinite(values[j]))
                sum += __expf(values[j] - top);
    }
    for (; i < rows; i += blockDim.x) {
        const float value = logits[i];
        if (isfinite(value))
            sum += __expf(value - top);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor(sum, offset, 32);
    if ((threadIdx.x & 31U) == 0)
        partial[threadIdx.x >> 5U] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        for (unsigned w = 0; w < 32; ++w)
            total += partial[w];
        const float p = isfinite(top) && total > 0.0F ? 1.0F / total : 0.0F;
        const uint32_t physical = id >= rows ? UINT32_MAX :
            (table && id >= prefix ? static_cast<uint32_t>(table[id - prefix]) : id);
        // A bad index is reported as invalid without letting RemapDraftIds
        // access the table out of bounds.
        result[0] = id < rows ? id : 0;
        result[1] = __float_as_uint(p);
        result[2] = id;
        result[3] = physical;
    }
}
}

extern "C" bool lie_g01_draft_confidence(const float *logits, const int32_t *winner,
    uint32_t rows, const int32_t *table, uint32_t *result, void *stream) {
    if (!logits || !winner || !result || rows != (table ? small : full))
        return false;
    hipLaunchKernelGGL(DraftConfidence, dim3(1), dim3(1024), 0,
                       static_cast<hipStream_t>(stream), logits, winner, rows, table, result);
    return hipGetLastError() == hipSuccess;
}
