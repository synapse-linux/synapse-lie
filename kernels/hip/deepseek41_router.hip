// SPDX-License-Identifier: MIT
// Text/visual bias, wave selection and precise scoring from antirez/ds4 b3f50180
// (rocm/ds4_rocm_router.cuh and ds4_rocm.h).
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_router.h"
#include <hip/hip_runtime.h>

extern "C" __device__ __attribute__((pure)) float __ocml_exp_f32(float);
extern "C" __device__ __attribute__((pure)) float __ocml_log1p_f32(float);
extern "C" __device__ __attribute__((const)) float __ocml_sqrt_f32(float);

namespace {
constexpr uint32_t experts = LIE_DEEPSEEK41_EXPERTS;
constexpr uint32_t slots = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
constexpr uint32_t per_lane = experts / 32u;

__device__ float router_probability(float x) {
    if (x > 20.0f)
        return __ocml_sqrt_f32(x);
    const float e = __ocml_exp_f32(x);
    if (x < -10.0f)
        return __ocml_sqrt_f32(e);
    const float log = e < 0x1p-10f ? e * (1.0f - e * (0.5f - e / 3.0f)) : __ocml_log1p_f32(e);
    return __ocml_sqrt_f32(log);
}

struct candidate {
    float score, probability;
    uint32_t expert;
};

__device__ bool better(candidate a, candidate b) {
    return a.score > b.score || (a.score == b.score && a.expert < b.expert);
}

__global__ void select_experts(int32_t *selected, float *weights,
                               const float *logits, const float *bias, uint32_t rows) {
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x * 4u + threadIdx.x / 32u;
    if (row >= rows)
        return;
    logits += (size_t)row * experts;
    selected += (size_t)row * slots;
    weights += (size_t)row * slots;

    float scores[per_lane], probabilities[per_lane];
#pragma unroll
    for (uint32_t i = 0; i < per_lane; ++i) {
        const uint32_t expert = lane + 32u * i;
        probabilities[i] = router_probability(logits[expert]);
        scores[i] = probabilities[i] + bias[expert];
    }
    float chosen[slots];
    float sum = 0.0f;
    uint32_t picked = 0u;
#pragma unroll
    for (uint32_t k = 0; k < slots; ++k) {
        candidate best{-INFINITY, 0.0f, UINT32_MAX};
#pragma unroll
        for (uint32_t i = 0; i < per_lane; ++i) {
            const candidate entry{scores[i], probabilities[i], lane + 32u * i};
            if (!(picked & (1u << i)) && better(entry, best))
                best = entry;
        }
#pragma unroll
        for (uint32_t step = 16u; step; step >>= 1u) {
            const candidate other{
                __shfl_xor(best.score, step, 32),
                __shfl_xor(best.probability, step, 32),
                __shfl_xor(best.expert, step, 32)
            };
            if (better(other, best))
                best = other;
        }
        if (best.expert != UINT32_MAX && best.expert % 32u == lane)
            picked |= 1u << (best.expert / 32u);
        if (lane == 0u) {
            selected[k] = best.expert == UINT32_MAX ? -1 : (int32_t)best.expert;
            chosen[k] = best.probability;
            sum += best.probability;
        }
    }
    if (lane == 0u) {
        sum = fmaxf(sum, 0x1p-14f);
#pragma unroll
        for (uint32_t k = 0; k < slots; ++k)
            weights[k] = chosen[k] / sum * LIE_DEEPSEEK41_ROUTED_SCALE;
    }
}
}

extern "C" bool lie_hip_deepseek41_router(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_router_buffers *b, void *stream) {
    lie_deepseek41_router_plan plan;
    if (!lie_deepseek41_router_bind(catalog, r, b, &plan))
        return false;
    const lie_deepseek41_dense_buffers normalize{b->collapsed, b->norm_weight, b->normalized};
    const lie_deepseek41_dense_buffers project{b->normalized, b->gate, b->logits};
    if (!lie_hip_deepseek41_rms(&plan.normalize, &normalize, stream) ||
        !lie_hip_deepseek41_dense(&plan.project, &project, stream))
        return false;
    hipLaunchKernelGGL(select_experts, dim3(plan.select.x), dim3(plan.select.threads), 0,
        static_cast<hipStream_t>(stream), static_cast<int32_t *>(b->selected.data),
        static_cast<float *>(b->weights.data), static_cast<const float *>(b->logits.data),
        static_cast<const float *>(b->bias.data), r->rows);
    return hipGetLastError() == hipSuccess;
}
