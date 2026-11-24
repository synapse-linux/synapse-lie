// SPDX-License-Identifier: MIT
// Chunked bitonic selection from antirez/ds4 b3f50180, rocm/ds4_rocm_indexer.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_topk.h"
#include <hip/hip_runtime.h>

namespace {
__device__ inline bool better(float a, uint32_t ai, float b, uint32_t bi) {
    return a > b || (a == b && ai < bi);
}

template<uint32_t tile>
__global__ void select_topk(uint32_t *output, const uint32_t *input, const float *scores,
    lie_deepseek41_candidate_rows rows, uint32_t score_width, uint32_t group,
    uint32_t input_width, uint32_t output_width, uint32_t keep) {
    __shared__ float values[tile];
    __shared__ uint32_t indices[tile];

    const uint32_t token = blockIdx.x;
    const uint32_t chunk = blockIdx.y;
    const uint32_t positions = (rows.start + token + 1u) / rows.ratio;
    const uint32_t visible = (positions + group - 1u) / group;
    const float *scores_row = scores + (size_t)token * score_width;
    const uint32_t first = chunk * tile;
    const uint32_t *input_row = input ? input + (size_t)token * input_width : nullptr;
    for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) {
        const uint32_t slot = first + i;
        uint32_t id = UINT32_MAX;
        if (slot < input_width)
            id = input_row ? input_row[slot] : slot;
        if (id >= visible)
            id = UINT32_MAX;
        indices[i] = id;
        values[i] = id < visible ? scores_row[id] : -INFINITY;
    }
    __syncthreads();

    for (uint32_t size = 2u; size <= tile; size *= 2u) {
        for (uint32_t gap = size / 2u; gap; gap /= 2u) {
            for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) {
                const uint32_t other = i ^ gap;
                if (other <= i)
                    continue;
                const float a = values[i], b = values[other];
                const uint32_t ai = indices[i], bi = indices[other];
                const bool swap = (i & size) == 0u ? better(b, bi, a, ai) : better(a, ai, b, bi);
                if (swap) {
                    values[i] = b;
                    indices[i] = bi;
                    values[other] = a;
                    indices[other] = ai;
                }
            }
            __syncthreads();
        }
    }

    uint32_t *out = output + (size_t)token * output_width + chunk * keep;
    for (uint32_t i = threadIdx.x; i < keep; i += blockDim.x)
        out[i] = indices[i];
}

/* Own the mask's active width. The caller may pack it tightly or share
 * a wider row stride across layers. Stream ordering separates both writes. */
template<bool scatter>
__global__ void write_mask(float *mask, const uint32_t *selected,
                           uint32_t width, uint32_t stride, uint32_t keep) {
    const uint32_t row = blockIdx.x;
    const uint32_t count = scatter ? keep : width;
    float *out = mask + (size_t)row * stride;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        if constexpr (scatter) {
            const uint32_t slot = selected[(size_t)row * keep + i];
            if (slot < width)
                out[slot] = 0.0f;
        } else {
            out[i] = -INFINITY;
        }
    }
}

bool launch_pass(const lie_deepseek41_topk_request &r, const lie_deepseek41_topk_plan &p,
    const lie_deepseek41_topk_pass &pass, uint32_t *output, const uint32_t *input,
    const float *scores, hipStream_t stream) {
    using kernel_type = decltype(&select_topk<512>);
    kernel_type kernel;
    switch (pass.tile) {
    case 512:  kernel = select_topk<512>;  break;
    case 1024: kernel = select_topk<1024>; break;
    case 2048: kernel = select_topk<2048>; break;
    case 4096: kernel = select_topk<4096>; break;
    default: return false;
    }
    const uint32_t group = r.kind == LIE_DEEPSEEK41_TOPK_BLOCKS
        ? LIE_DEEPSEEK41_CANDIDATE_BLOCK : 1u;
    hipLaunchKernelGGL(kernel, dim3(pass.grid.x, pass.grid.y), dim3(pass.grid.threads), 0,
        stream, output, input, scores, r.rows, p.width, group,
        pass.input_width, pass.output_width, p.selected);
    return hipGetLastError() == hipSuccess;
}
}

extern "C" bool lie_hip_deepseek41_topk(const lie_deepseek41_topk_request *r,
    const lie_deepseek41_topk_buffers *b, void *opaque) {
    lie_deepseek41_topk_plan plan;
    if (!lie_deepseek41_topk_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    auto *selected = static_cast<uint32_t *>(b->selected.data);
    auto *scratch = static_cast<uint32_t *>(b->scratch.data);
    const auto *scores = static_cast<const float *>(b->scores.data);
    for (uint32_t i = 0; i < plan.count; ++i) {
        const lie_deepseek41_topk_pass &pass = plan.pass[i];
        uint32_t *output = i + 1u == plan.count ? selected : scratch + pass.output_offset;
        const uint32_t *input = i ? scratch + pass.input_offset : nullptr;
        if (!launch_pass(*r, plan, pass, output, input, scores, stream))
            return false;
    }
    if (plan.mask_bytes) {
        auto *mask = static_cast<float *>(b->mask.data);
        hipLaunchKernelGGL(write_mask<false>, dim3(r->rows.rows), dim3(256), 0, stream,
            mask, nullptr, plan.width, r->mask_stride, plan.selected);
        if (hipGetLastError() != hipSuccess)
            return false;
        hipLaunchKernelGGL(write_mask<true>, dim3(r->rows.rows), dim3(256), 0, stream,
            mask, selected, plan.width, r->mask_stride, plan.selected);
        if (hipGetLastError() != hipSuccess)
            return false;
    }
    return true;
}
