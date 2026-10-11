// SPDX-License-Identifier: MIT
// Direct CUDA execution of original Antirez IQ2_XXS/Q2_K expert bytes.
// The IQ2_XXS codebook is the hash-verified upstream table in this directory;
// no weights are decoded, repacked or converted during loading.
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "experts.cuh"
#include "qwen4exp_iq2xxs_grid.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace {
__device__ __forceinline__ uint32_t load_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ float iq2_xxs_value(const uint8_t *row, uint32_t k) {
    const uint32_t block_index = k >> 8u;
    const uint32_t local = k & 255u;
    const uint32_t group = local >> 5u;
    const uint32_t in_group = local & 31u;
    const uint32_t sub = in_group >> 3u;
    const uint32_t lane = in_group & 7u;
    const uint8_t *block = row + (uint64_t)block_index * 66u;
    const uint8_t *qs = block + 2u + group * 8u;
    const uint8_t code = qs[sub];
    const uint32_t aux = load_u32(qs + 4u);
    const uint32_t sign7 = (aux >> (7u * sub)) & 127u;
    const uint32_t signs = sign7 ^ ((__popc(sign7) & 1u) << 7u);
    const uint32_t magnitude =
        (uint32_t)((lie_qwen4exp_iq2xxs_grid[code] >> (8u * lane)) & 255u);
    const float d = __half2float(*reinterpret_cast<const __half *>(block));
    const float scale = (float)((aux >> 27u) | 1u) * 0.125f;
    const float signed_magnitude = (signs & (1u << lane)) ? -(float)magnitude : (float)magnitude;
    return (d * scale) * signed_magnitude;
}

__device__ __forceinline__ float q2_k_value(const uint8_t *row, uint32_t k) {
    const uint32_t block_index = k >> 8u;
    const uint32_t local = k & 255u;
    const uint32_t chunk = local >> 7u;
    const uint32_t within = local & 127u;
    const uint32_t group = within >> 4u;
    const uint32_t shift = (group >> 1u) * 2u;
    const uint32_t side = group & 1u;
    const uint32_t q_index = chunk * 32u + side * 16u + (within & 15u);
    const uint8_t *block = row + (uint64_t)block_index * 84u;
    const uint8_t scale = block[group + chunk * 8u];
    const uint8_t q = (block[16u + q_index] >> shift) & 3u;
    const float d = __half2float(*reinterpret_cast<const __half *>(block + 80u));
    const float dmin = __half2float(*reinterpret_cast<const __half *>(block + 82u));
    return d * (float)(scale & 15u) * (float)q - dmin * (float)(scale >> 4u);
}

__global__ void qwen4exp_q2_expert_mm(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ expert_ids, void *__restrict__ output,
    uint32_t rows, uint32_t output_rows, uint32_t physical_k,
    uint32_t logical_k, uint32_t input_stride, uint32_t experts,
    uint32_t top_k, uint32_t weight_type, uint32_t shared_expert_id,
    uint32_t input_per_route, uint32_t output_bf16,
    uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t routed_row = blockIdx.y;
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    const uint32_t token = routed_row / top_k;
    const int32_t expert_id = expert_ids[routed_row];
    if (shared_expert_id && expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0) {
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                else static_cast<float *>(output)[at] = 0.0f;
            }
        }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) {
            atomicOr(status, 1u);
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                else static_cast<float *>(output)[at] = 0.0f;
            }
        }
        return;
    }
    const uint64_t row_bytes =
        (uint64_t)(physical_k / 256u) * (weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS ? 66u : 84u);
    const uint8_t *row_weights[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid[t] = out_row < output_rows;
        row_weights[t] = valid[t] ? weights +
            ((uint64_t)(uint32_t)expert_id * output_rows + out_row) * row_bytes : weights;
    }
    const uint32_t input_row = input_per_route ? routed_row : token;
    const __nv_bfloat16 *row_x = x + (uint64_t)input_row * input_stride;
    float sums[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        const float xv = k < logical_k ? __bfloat162float(row_x[k]) : 0.0f;
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid[t]) continue;
            const float wv = weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
                ? iq2_xxs_value(row_weights[t], k) : q2_k_value(row_weights[t], k);
            sums[t] = fmaf(xv, wv, sums[t]);
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            sums[t] += __shfl_down_sync(0xffffffffu, sums[t], offset);
    __shared__ float warp_sum[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            warp_sum[warp][t] = sums[t];
    __syncthreads();
    if (warp == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            float total = lane < 4 ? warp_sum[lane][t] : 0.0f;
            for (int offset = 2; offset; offset >>= 1)
                total += __shfl_down_sync(0xffffffffu, total, offset);
            if (lane == 0 && valid[t]) {
                const uint32_t out_row = out_first + t;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(total);
                else static_cast<float *>(output)[at] = total;
            }
        }
    }
    (void)rows;
}

__global__ void qwen4exp_iq2_gate_up(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,
    const int32_t *__restrict__ expert_ids,
    __nv_bfloat16 *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t input_stride,
    uint32_t top_k, uint32_t experts, uint32_t shared_expert_id,
    float swiglu_limit, uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t routed_row = blockIdx.y;
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    const uint32_t token = routed_row / top_k;
    const int32_t expert_id = expert_ids[routed_row];
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                output[(uint64_t)routed_row * output_rows + out_row] = __float2bfloat16_rn(0.0f);
            }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) {
            atomicOr(status, 1u);
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                output[(uint64_t)routed_row * output_rows + out_row] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) * 66u;
    const __nv_bfloat16 *row_x = x + (uint64_t)token * input_stride;
    const uint8_t *gate_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    const uint8_t *up_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    float gate_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    float up_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid[t] = out_row < output_rows;
        const uint64_t weight_row = (uint64_t)(uint32_t)expert_id * output_rows + out_row;
        gate_row[t] = valid[t] ? gate_weights + weight_row * row_bytes : gate_weights;
        up_row[t] = valid[t] ? up_weights + weight_row * row_bytes : up_weights;
    }
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        const float xv = __bfloat162float(row_x[k]);
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid[t]) continue;
            gate_sum[t] = fmaf(xv, iq2_xxs_value(gate_row[t], k), gate_sum[t]);
            up_sum[t] = fmaf(xv, iq2_xxs_value(up_row[t], k), up_sum[t]);
        }
    }
    for (int offset = 16; offset; offset >>= 1) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            gate_sum[t] += __shfl_down_sync(0xffffffffu, gate_sum[t], offset);
            up_sum[t] += __shfl_down_sync(0xffffffffu, up_sum[t], offset);
        }
    }
    __shared__ float warp_gate[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    __shared__ float warp_up[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    if (lane == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            warp_gate[warp][t] = gate_sum[t];
            warp_up[warp][t] = up_sum[t];
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            float gate_total = lane < 4 ? warp_gate[lane][t] : 0.0f;
            float up_total = lane < 4 ? warp_up[lane][t] : 0.0f;
            for (int offset = 2; offset; offset >>= 1) {
                gate_total += __shfl_down_sync(0xffffffffu, gate_total, offset);
                up_total += __shfl_down_sync(0xffffffffu, up_total, offset);
            }
            if (lane == 0 && valid[t]) {
                const uint32_t out_row = out_first + t;
                const float activated = swiglu(gate_total, up_total, swiglu_limit);
                output[(uint64_t)routed_row * output_rows + out_row] =
                    __float2bfloat16_rn(activated);
            }
        }
    }
}

/* Prefill variant: one CTA reuses each decoded weight across four routes in
 * the same expert group. Every item is still scattered to its original route
 * index, preserving router/HC ordering. */
__global__ void qwen4exp_q2_expert_mm_grouped(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ items, const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts, void *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t logical_k,
    uint32_t input_stride, uint32_t top_k, uint32_t experts,
    uint32_t weight_type, uint32_t shared_expert_id,
    uint32_t input_per_route, uint32_t output_bf16, uint32_t route_tile,
    uint32_t groups_per_item, uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (__ldg(counts + 2)) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint32_t item = blockIdx.y / groups_per_item;
    if (item >= (uint32_t)__ldg(counts)) return;
    const uint32_t group_offset = (blockIdx.y % groups_per_item) * 4u;
    const int32_t expert_id = __ldg(items + 3u * item);
    const uint32_t first = (uint32_t)__ldg(items + 3u * item + 1u);
    const uint32_t count = (uint32_t)__ldg(items + 3u * item + 2u);
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    uint32_t route[4] = {0u, 0u, 0u, 0u};
    uint32_t active[4] = {0u, 0u, 0u, 0u};
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t offset = group_offset + r;
        active[r] = offset < count && offset < route_tile;
        if (active[r]) route[r] = (uint32_t)__ldg(members + first + offset);
    }
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t r = 0; r < 4u; ++r)
                if (active[r])
                    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                        const uint32_t out_row = out_first + t;
                        if (out_row >= output_rows) break;
                        const uint64_t at = (uint64_t)route[r] * output_rows + out_row;
                        if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                        else static_cast<float *>(output)[at] = 0.0f;
                    }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) *
        (weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS ? 66u : 84u);
    const uint8_t *row_weights[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid_out[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid_out[t] = out_row < output_rows;
        row_weights[t] = valid_out[t] ? weights +
            ((uint64_t)(uint32_t)expert_id * output_rows + out_row) * row_bytes : weights;
    }
    float sums[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid_out[t]) continue;
            const float wv = weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
                ? iq2_xxs_value(row_weights[t], k) : q2_k_value(row_weights[t], k);
            for (uint32_t r = 0; r < 4u; ++r) {
                if (!active[r]) continue;
                const uint32_t input_row = input_per_route ? route[r] : route[r] / top_k;
                const __nv_bfloat16 *row_x = x + (uint64_t)input_row * input_stride;
                const float xv = k < logical_k ? __bfloat162float(row_x[k]) : 0.0f;
                sums[t][r] = fmaf(xv, wv, sums[t][r]);
            }
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r)
                sums[t][r] += __shfl_down_sync(0xffffffffu, sums[t][r], offset);
    __shared__ float warp_sum[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r)
                warp_sum[warp][t][r] = sums[t][r];
    __syncthreads();
    if (warp == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                float total = lane < 4u ? warp_sum[lane][t][r] : 0.0f;
                for (int offset = 2; offset; offset >>= 1)
                    total += __shfl_down_sync(0xffffffffu, total, offset);
                if (lane == 0 && active[r] && valid_out[t]) {
                    const uint64_t at = (uint64_t)route[r] * output_rows + out_first + t;
                    if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(total);
                    else static_cast<float *>(output)[at] = total;
                }
            }
}

__global__ void qwen4exp_iq2_gate_up_grouped(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,
    const int32_t *__restrict__ items, const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts, __nv_bfloat16 *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t input_stride,
    uint32_t top_k, uint32_t experts, uint32_t shared_expert_id,
    float swiglu_limit, uint32_t route_tile, uint32_t groups_per_item,
    uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (__ldg(counts + 2)) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint32_t item = blockIdx.y / groups_per_item;
    if (item >= (uint32_t)__ldg(counts)) return;
    const uint32_t group_offset = (blockIdx.y % groups_per_item) * 4u;
    const int32_t expert_id = __ldg(items + 3u * item);
    const uint32_t first = (uint32_t)__ldg(items + 3u * item + 1u);
    const uint32_t count = (uint32_t)__ldg(items + 3u * item + 2u);
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    uint32_t route[4] = {0u, 0u, 0u, 0u};
    uint32_t active[4] = {0u, 0u, 0u, 0u};
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t offset = group_offset + r;
        active[r] = offset < count && offset < route_tile;
        if (active[r]) route[r] = (uint32_t)__ldg(members + first + offset);
    }
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t r = 0; r < 4u; ++r)
                if (active[r])
                    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                        const uint32_t out_row = out_first + t;
                        if (out_row >= output_rows) break;
                        output[(uint64_t)route[r] * output_rows + out_row] = __float2bfloat16_rn(0.0f);
                    }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) * 66u;
    const uint8_t *gate_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    const uint8_t *up_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid_out[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid_out[t] = out_row < output_rows;
        const uint64_t weight_row = (uint64_t)(uint32_t)expert_id * output_rows + out_row;
        gate_row[t] = valid_out[t] ? gate_weights + weight_row * row_bytes : gate_weights;
        up_row[t] = valid_out[t] ? up_weights + weight_row * row_bytes : up_weights;
    }
    float gate_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    float up_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid_out[t]) continue;
            const float gv = iq2_xxs_value(gate_row[t], k);
            const float uv = iq2_xxs_value(up_row[t], k);
            for (uint32_t r = 0; r < 4u; ++r) {
                if (!active[r]) continue;
                const uint32_t token = route[r] / top_k;
                const float xv = __bfloat162float(x[(uint64_t)token * input_stride + k]);
                gate_sum[t][r] = fmaf(xv, gv, gate_sum[t][r]);
                up_sum[t][r] = fmaf(xv, uv, up_sum[t][r]);
            }
        }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                gate_sum[t][r] += __shfl_down_sync(0xffffffffu, gate_sum[t][r], offset);
                up_sum[t][r] += __shfl_down_sync(0xffffffffu, up_sum[t][r], offset);
            }
    __shared__ float warp_gate[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    __shared__ float warp_up[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                warp_gate[warp][t][r] = gate_sum[t][r];
                warp_up[warp][t][r] = up_sum[t][r];
            }
    __syncthreads();
    if (warp == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                float g = lane < 4u ? warp_gate[lane][t][r] : 0.0f;
                float u = lane < 4u ? warp_up[lane][t][r] : 0.0f;
                for (int offset = 2; offset; offset >>= 1) {
                    g += __shfl_down_sync(0xffffffffu, g, offset);
                    u += __shfl_down_sync(0xffffffffu, u, offset);
                }
                if (lane == 0 && active[r] && valid_out[t]) {
                    const float value = swiglu(g, u, swiglu_limit);
                    output[(uint64_t)route[r] * output_rows + out_first + t] =
                        __float2bfloat16_rn(value);
                }
            }
}

static lie_status cuda_result(cudaError_t result, lie_error *e) {
    if (result == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                         "Qwen4Exp Q2 expert enqueue failed: %s", cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}
}

static lie_status expert_enqueue_impl(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e, bool clear_status) {
    lie_cuda_qwen4exp_expert_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_expert_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    if (clear_status) {
        st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
        if (st != LIE_OK) return st;
    }
    if (a->grouped_prefill) {
        const uint32_t route_tile = a->route_plan.route_tile;
        const uint32_t groups_per_item = (route_tile + 3u) / 4u;
        qwen4exp_q2_expert_mm_grouped<<<dim3(sizes.grid_output, sizes.grid_groups), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->weights.data),
            static_cast<const int32_t *>(a->route_plan.items.data),
            static_cast<const int32_t *>(a->route_plan.members.data),
            static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
            a->output_rows, a->physical_k, a->logical_k, a->input_stride,
            a->top_k, a->experts, a->weight_type, a->shared_expert_id,
            a->input_per_route, a->output_bf16, route_tile, groups_per_item,
            static_cast<uint32_t *>(a->status.data));
    } else {
        qwen4exp_q2_expert_mm<<<dim3(sizes.grid_output, sizes.grid_rows), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),
            a->output.data, a->rows, a->output_rows,
            a->physical_k, a->logical_k, a->input_stride, a->experts,
            a->top_k, a->weight_type, a->shared_expert_id, a->input_per_route, a->output_bf16,
            static_cast<uint32_t *>(a->status.data));
    }
    return cuda_result(cudaGetLastError(), e);
}

extern "C" lie_status lie_cuda_qwen4exp_expert_enqueue(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    return expert_enqueue_impl(a, e, true);
}

extern "C" lie_status lie_cuda_qwen4exp_expert_enqueue_sticky(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    return expert_enqueue_impl(a, e, false);
}

extern "C" lie_status lie_cuda_qwen4exp_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *a, lie_error *e) {
    lie_cuda_qwen4exp_gate_up_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_gate_up_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
    if (st != LIE_OK) return st;
    if (a->grouped_prefill) {
        const uint32_t route_tile = a->route_plan.route_tile;
        const uint32_t groups_per_item = (route_tile + 3u) / 4u;
        qwen4exp_iq2_gate_up_grouped<<<dim3(sizes.grid_output, sizes.grid_groups), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->gate_weights.data),
            static_cast<const uint8_t *>(a->up_weights.data),
            static_cast<const int32_t *>(a->route_plan.items.data),
            static_cast<const int32_t *>(a->route_plan.members.data),
            static_cast<const int32_t *>(a->route_plan.counts.data),
            static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
            a->physical_k, a->input_stride, a->top_k, a->experts,
            a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
            static_cast<uint32_t *>(a->status.data));
    } else {
        qwen4exp_iq2_gate_up<<<dim3(sizes.grid_output, sizes.grid_rows), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->gate_weights.data),
            static_cast<const uint8_t *>(a->up_weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),
            static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
            a->physical_k, a->input_stride, a->top_k, a->experts,
            a->shared_expert_id, a->swiglu_limit,
            static_cast<uint32_t *>(a->status.data));
    }
    return cuda_result(cudaGetLastError(), e);
}
