// SPDX-License-Identifier: MIT
// F32 attention from antirez/ds4 b3f50180, rocm/ds4_rocm_attention.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "deepseek41_wave.hpp"
#include "lie/deepseek41_attention_bounds.h"

namespace {
constexpr uint32_t dim = LIE_DEEPSEEK41_HEAD_WIDTH;
constexpr uint32_t keep = LIE_DEEPSEEK41_POSITION_TOPK;
constexpr uint32_t threads = 256u;
constexpr uint32_t wave_width = 32u;

struct AttentionRows {
    const float *raw;
    const float *compressed;
    uint32_t raw_capacity;
    lie_deepseek41_attention_bounds bounds;
    const uint32_t *indices;

    __device__ const float *at(uint32_t row) const {
        if (row < bounds.raw_count) {
            const uint32_t slot = (bounds.raw_first + row) % raw_capacity;
            return raw + (size_t)slot * dim;
        }
        const uint32_t offset = row - bounds.raw_count;
        const uint32_t slot = indices ? indices[offset] : offset;
        return slot < bounds.compressed_visible ? compressed + (size_t)slot * dim : nullptr;
    }
};

__global__ void ascending_ids(uint32_t *output, const uint32_t *selected,
                              lie_deepseek41_attention_request r) {
    __shared__ uint32_t ids[keep];
    const uint32_t lane = threadIdx.x, row = blockIdx.x;
    const uint32_t visible = (r.start + row + 1u) / r.ratio;
    const size_t at = (size_t)row * keep + lane;
    // Short prefill rows only initialize the visible prefix.
    ids[lane] = lane < visible ? selected[at] : UINT32_MAX;
    __syncthreads();
    for (uint32_t size = 2u; size <= keep; size *= 2u) {
        for (uint32_t gap = size / 2u; gap; gap /= 2u) {
            const uint32_t other = lane ^ gap;
            if (other > lane) {
                const uint32_t a = ids[lane], b = ids[other];
                const bool swap = (lane & size) == 0u ? b < a : a < b;
                if (swap) {
                    ids[lane] = b;
                    ids[other] = a;
                }
            }
            __syncthreads();
        }
    }
    output[at] = ids[lane];
}

__device__ uint32_t visible_indices(uint32_t *out, const uint32_t *ids,
                                   uint32_t visible, uint32_t stride) {
    uint32_t count = 0;
    const uint32_t slots = min(visible, stride);
    for (uint32_t i = 0; i < slots; ++i)
        if (ids[i] < visible)
            out[count++] = ids[i];
    return count;
}

__global__ void attention_one(float *output, const float *queries, const float *raw,
                              const float *compressed, const float *sinks,
                              const uint32_t *selected, lie_deepseek41_attention_request r) {
    __shared__ float scores[LIE_DEEPSEEK41_RAW_WINDOW + keep];
    __shared__ float reduce[threads];
    __shared__ uint32_t indices[keep], compact_count;
    const uint32_t head = blockIdx.y, lane = threadIdx.x;
    const auto bounds = lie_deepseek41_attention_bounds_at(r, 0);
    const auto *used = selected;
    uint32_t comp_count = selected ? min(bounds.compressed_visible, r.selected_stride)
                                   : bounds.compressed_visible;
    // Indexed prefill discards invalid IDs. Decode follows the direct gather,
    // for which an invalid ID is represented as a NaN row.
    const bool indexed = r.prefill && selected;
    if (indexed) {
        if (!lane)
            compact_count = visible_indices(indices, selected, bounds.compressed_visible, r.selected_stride);
        __syncthreads();
        comp_count = compact_count;
        used = indices;
    }
    const AttentionRows kv = {raw, compressed, r.raw_capacity, bounds, used};
    const float *query = queries + (size_t)head * dim;
    const uint32_t count = bounds.raw_count + comp_count;
    const float scale = rsqrtf((float)dim), sink = sinks[head];
    float local_max = sink;
    if (indexed && comp_count) {
        // The one-row indexed prefill fallback reduces each score in 8 lanes.
        const uint32_t score_lane = lane & 7u;
        for (uint32_t row = lane / 8u; row < count; row += threads / 8u) {
            const float *key = kv.at(row);
            float dot = 0.0f;
            for (uint32_t d = score_lane; d < dim; d += 8u)
                dot += query[d] * key[d];
            for (uint32_t step = 4u; step; step /= 2u)
                dot += __shfl_down(dot, step, 8);
            if (!score_lane)
                scores[row] = dot * scale;
        }
        __syncthreads();
        for (uint32_t row = lane; row < count; row += threads)
            local_max = fmaxf(local_max, scores[row]);
    } else {
        for (uint32_t row = lane; row < count; row += threads) {
            const float *key = kv.at(row);
            float dot = 0.0f;
            if (key) {
                for (uint32_t d = 0; d < dim; ++d)
                    dot += query[d] * key[d];
            } else {
                dot = NAN;
            }
            scores[row] = dot * scale;
            local_max = fmaxf(local_max, scores[row]);
        }
    }
    reduce[lane] = local_max;
    __syncthreads();
    for (uint32_t step = threads / 2u; step; step /= 2u) {
        if (lane < step)
            reduce[lane] = fmaxf(reduce[lane], reduce[lane + step]);
        __syncthreads();
    }
    const float peak = reduce[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (uint32_t row = lane; row < count; row += threads) {
        scores[row] = expf(scores[row] - peak);
        local_sum += scores[row];
    }
    reduce[lane] = local_sum;
    __syncthreads();
    for (uint32_t step = threads / 2u; step; step /= 2u) {
        if (lane < step)
            reduce[lane] += reduce[lane + step];
        __syncthreads();
    }
    const float denom = reduce[0] + expf(sink - peak);
    float lo = 0.0f, hi = 0.0f;
    for (uint32_t row = 0; row < count; ++row) {
        const float *value = kv.at(row);
        const float p = scores[row];
        lo += (value ? value[lane] : NAN) * p;
        hi += (value ? value[lane + threads] : NAN) * p;
    }
    const size_t offset = (size_t)head * dim + lane;
    output[offset] = lo / denom;
    output[offset + threads] = hi / denom;
}

__device__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ void accumulate(float4 &out, float4 value, float old, float weight) {
    out.x = out.x * old + value.x * weight;
    out.y = out.y * old + value.y * weight;
    out.z = out.z * old + value.z * weight;
    out.w = out.w * old + value.w * weight;
}

template<bool indexed>
__global__ void attention_batch(float *output, const float *queries, const float *raw,
    const float *compressed, const float *sinks, const uint32_t *sorted,
    lie_deepseek41_attention_request r) {
    constexpr uint32_t group = indexed ? 32u : 8u;
    constexpr uint32_t stage = indexed ? 8u : 4u;
    constexpr uint32_t vector_width = dim / 4u;
    __shared__ float4 staged[stage * vector_width];
    __shared__ uint32_t indices[indexed ? keep : 1u], compact_count;
    const uint32_t token = blockIdx.x, lane = threadIdx.x % wave_width;
    const uint32_t head = blockIdx.y * group + threadIdx.x / wave_width;
    const bool live = head < r.heads;
    const auto bounds = lie_deepseek41_attention_bounds_at(r, token);
    uint32_t comp_count = bounds.compressed_visible;
    if constexpr (indexed) {
        if (!threadIdx.x)
            compact_count = visible_indices(indices, sorted + (size_t)token * keep,
                                             bounds.compressed_visible, keep);
        __syncthreads();
        comp_count = compact_count;
    }
    const AttentionRows kv = {raw, compressed, r.raw_capacity, bounds, indexed ? indices : nullptr};
    const uint32_t count = bounds.raw_count + comp_count;
    const float scale = rsqrtf((float)dim);
    const size_t head_at = ((size_t)token * r.heads + head) * vector_width;
    float4 query[4] = {}, acc[4] = {};
    if (live) {
        const auto *base = reinterpret_cast<const float4 *>(queries) + head_at;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            query[i] = base[lane + i * wave_width];
    }
    float peak = live ? sinks[head] : -INFINITY;
    float sum = indexed && live ? 1.0f : 0.0f;
    // The indexed F32 path normalizes online. The contiguous F32 path
    // retains upstream's first maximum pass and second accumulation pass.
    constexpr uint32_t passes = indexed ? 1u : 2u;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        if (!indexed && pass && live)
            sum = expf(sinks[head] - peak);
        for (uint32_t start = 0; start < count; start += stage) {
            const uint32_t block_rows = min(stage, count - start);
            for (uint32_t off = threadIdx.x; off < block_rows * vector_width; off += blockDim.x) {
                const auto *src = reinterpret_cast<const float4 *>(kv.at(start + off / vector_width));
                staged[off] = src[off % vector_width];
            }
            __syncthreads();
            if (live) {
                for (uint32_t row = 0; row < block_rows; ++row) {
                    float4 value[4];
#pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i)
                        value[i] = staged[row * vector_width + lane + i * wave_width];
                    const float dot = dot4(query[0], value[0]) + dot4(query[1], value[1]) +
                                      dot4(query[2], value[2]) + dot4(query[3], value[3]);
                    const float score = __shfl(lie::deepseek41_hip::wave_sum(dot) * scale, 0, wave_width);
                    if constexpr (indexed) {
                        const float next = fmaxf(peak, score);
                        const float old = expf(peak - next), weight = expf(score - next);
                        peak = next;
                        sum = sum * old + weight;
#pragma unroll
                        for (uint32_t i = 0; i < 4u; ++i)
                            accumulate(acc[i], value[i], old, weight);
                    } else if (!pass) {
                        peak = fmaxf(peak, score);
                    } else {
                        const float weight = expf(score - peak);
                        sum += weight;
#pragma unroll
                        for (uint32_t i = 0; i < 4u; ++i)
                            accumulate(acc[i], value[i], 1.0f, weight);
                    }
                }
            }
            __syncthreads();
        }
    }
    if (live) {
        auto *base = reinterpret_cast<float4 *>(output) + head_at;
        const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const float4 a = acc[i];
            base[lane + i * wave_width] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
        }
    }
}
}

extern "C" bool lie_hip_deepseek41_attention(const lie_deepseek41_attention_request *r,
    const lie_deepseek41_attention_buffers *b, void *opaque) {
    lie_deepseek41_attention_plan plan;
    if (!lie_deepseek41_attention_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    auto *output = static_cast<float *>(b->output.data);
    const auto *query = static_cast<const float *>(b->queries.data);
    const auto *raw = static_cast<const float *>(b->raw_kv.data);
    const auto *comp = static_cast<const float *>(b->compressed_kv.data);
    const auto *sinks = static_cast<const float *>(b->sinks.data);
    const auto *ids = plan.selected_bytes ? static_cast<const uint32_t *>(b->selected.data) : nullptr;
    const dim3 grid(plan.attention.x, plan.attention.y);
    if (plan.sort.x) {
        auto *sorted = static_cast<uint32_t *>(b->sorted.data);
        hipLaunchKernelGGL(ascending_ids, dim3(plan.sort.x), dim3(plan.sort.threads), 0, stream,
            sorted, ids, *r);
        if (hipGetLastError() != hipSuccess)
            return false;
        ids = sorted;
    }
    if (r->rows == 1u) {
        hipLaunchKernelGGL(attention_one, grid, dim3(plan.attention.threads), 0, stream,
            output, query, raw, comp, sinks, ids, *r);
    } else {
        const auto kernel = ids ? attention_batch<true> : attention_batch<false>;
        hipLaunchKernelGGL(kernel, grid, dim3(plan.attention.threads), 0, stream,
            output, query, raw, comp, sinks, ids, *r);
    }
    return hipGetLastError() == hipSuccess;
}
