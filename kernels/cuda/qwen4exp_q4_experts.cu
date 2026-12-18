// SPDX-License-Identifier: MIT
// Four independent warp outputs, vector-four K-stride128 and XOR reduction:
// matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh::moe_mv/value4 (third_party/ds4-spark-top5/LICENSE).
// Original Q4_K and corrected MXFP4 wire semantics: ggml facdc44a67da17df4433adcc468b424f48e9ded2
// (third_party/ggml-mtp-codec-{LICENSE,NOTICE,source.json}). C17 owns loans/order.
// BF16 activation/SwiGLU boundaries retain the existing TensorFold MIT leaf.
#include "cuda_qwen4exp_q4_experts_internal.h"
#include "bf16_vector.cuh"
#include "experts.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
namespace {
using B = __nv_bfloat16;
__device__ __forceinline__ unsigned code_word(const unsigned char *p) {
    /* Four bounded bytes, also safe for the odd-aligned 17-byte MX blocks. */
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
template<bool AlignedWords = false>
__device__ __forceinline__ float4 q4_value4(const unsigned char *row, unsigned k) {
    const unsigned char *b = row + (k / 256) * 144;
    const unsigned j = k % 256, g = j / 32;
    const unsigned char *qs = b + 16 + (j / 64) * 32 + j % 32;
    unsigned sc, mn, codes;
    unsigned short scale_half, minimum_half;
    if constexpr (AlignedWords) {
        // The aligned route borrows the same 16-byte header and four code
        // bytes. Blocks and rows are multiples of 16, and k is a multiple of 4.
        uint4 header;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];"
            : "=r"(header.x), "=r"(header.y), "=r"(header.z), "=r"(header.w) : "l"(b) : "memory");
        asm volatile("ld.global.b32 %0,[%1];" : "=r"(codes) : "l"(qs) : "memory");
        const unsigned shift = (g % 4) * 8;
        const unsigned lo = (header.y >> shift) & 255u;
        const unsigned hi = (header.z >> shift) & 255u;
        const unsigned tail = (header.w >> shift) & 255u;
        sc = g < 4 ? lo & 63u : (tail & 15u) | ((lo >> 6) << 4);
        mn = g < 4 ? hi & 63u : (tail >> 4) | ((hi >> 6) << 4);
        scale_half = (unsigned short)header.x;
        minimum_half = (unsigned short)(header.x >> 16);
    } else {
        const unsigned char *s = b + 4;
        sc = g < 4 ? s[g] & 63u : (s[g + 4] & 15u) | ((s[g - 4] >> 6) << 4);
        mn = g < 4 ? s[g + 4] & 63u : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        scale_half = (unsigned short)((unsigned)b[0] | ((unsigned)b[1] << 8));
        minimum_half = (unsigned short)((unsigned)b[2] | ((unsigned)b[3] << 8));
        codes = code_word(qs);
    }
    const float ds = __fmul_rn(__half2float(__ushort_as_half(scale_half)), (float)sc);
    const float ms = __fmul_rn(__half2float(__ushort_as_half(minimum_half)), (float)mn);
    float values[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (codes >> (i * 8 + (g & 1) * 4)) & 15u;
        values[i] = __fsub_rn(__fmul_rn(ds, (float)code), ms);
    }
    return make_float4(values[0], values[1], values[2], values[3]);
}
// Keep the direct C1 load and conversion sequence qualified on GB10 separate
// from the grouped prefill transport. Both read the same Q4_K wire format.
__device__ __forceinline__ float4 q4_value4_decode_c1(const unsigned char *row, unsigned k) {
    const unsigned char *b = row + (k / 256) * 144, *s = b + 4;
    const unsigned j = k % 256, g = j / 32;
    const unsigned sc = g < 4 ? s[g] & 63u : (s[g + 4] & 15u) | ((s[g - 4] >> 6) << 4);
    const unsigned mn = g < 4 ? s[g + 4] & 63u : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const unsigned codes = code_word(b + 16 + (j / 64) * 32 + j % 32);
    const float ds = __fmul_rn(__half2float(__ushort_as_half((unsigned)b[0] | ((unsigned)b[1] << 8))), (float)sc);
    const float ms = __fmul_rn(__half2float(__ushort_as_half((unsigned)b[2] | ((unsigned)b[3] << 8))), (float)mn);
    float values[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (codes >> (i * 8 + (g & 1) * 4)) & 15u;
        values[i] = __fsub_rn(__fmul_rn(ds, (float)code), ms);
    }
    return make_float4(values[0], values[1], values[2], values[3]);
}
template<unsigned Count>
__device__ __forceinline__ void mx_values(const unsigned char *row, unsigned k,
                                          unsigned codes, float (&values)[Count]) {
    const unsigned char *b = row + (k / 32) * 17;
    const unsigned bits = b[0] < 2 ? 0x00200000u << b[0] : ((unsigned)b[0] - 1u) << 23;
    #pragma unroll
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned code = (codes >> (i * 8 + (k % 32 / 16) * 4)) & 15u, mag = code & 7u;
        const int doubled = mag < 2 ? (int)mag : (int)((2u + (mag & 1u)) << ((mag >> 1) - 1));
        values[i] = __fmul_rn(__uint_as_float(bits), (float)(code & 8u ? -doubled : doubled));
    }
}
__device__ __forceinline__ float4 mx_value4(const unsigned char *row, unsigned k) {
    const unsigned char *codes = row + (k / 32) * 17 + 1 + k % 16;
    float values[4];
    mx_values(row, k, code_word(codes), values);
    return make_float4(values[0], values[1], values[2], values[3]);
}
__device__ __forceinline__ float4 mx_value4_decode_c1(const unsigned char *row, unsigned k) {
    const unsigned char *b = row + (k / 32) * 17;
    const unsigned codes = code_word(b + 1 + k % 16);
    const unsigned bits = b[0] < 2 ? 0x00200000u << b[0] : ((unsigned)b[0] - 1u) << 23;
    float values[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (codes >> (i * 8 + (k % 32 / 16) * 4)) & 15u, mag = code & 7u;
        const int doubled = mag < 2 ? (int)mag : (int)((2u + (mag & 1u)) << ((mag >> 1) - 1));
        values[i] = __fmul_rn(__uint_as_float(bits), (float)(code & 8u ? -doubled : doubled));
    }
    return make_float4(values[0], values[1], values[2], values[3]);
}
__device__ __forceinline__ bool unsupported_bf16(unsigned bits) {
    const unsigned magnitude = bits & 0x7fffu;
    return magnitude >= 0x7f80u || (magnitude != 0 && magnitude < 0x0080u);
}
__device__ __forceinline__ unsigned mx_bf16_pair(const unsigned char *row, unsigned k,
                                                 bool &fallback) {
    const unsigned char *codes = row + (k / 32) * 17 + 1 + k % 16;
    float values[2];
    mx_values(row, k, (unsigned)codes[0] | ((unsigned)codes[1] << 8), values);
    const unsigned a = __float_as_uint(values[0]), b = __float_as_uint(values[1]);
    fallback |= ((a | b) & 0xffffu) || unsupported_bf16(a >> 16) || unsupported_bf16(b >> 16);
    return (a >> 16) | (b & 0xffff0000u);
}
__device__ __forceinline__ float reduce(float v) {
    for (unsigned d = 16; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}
__device__ __forceinline__ float down_row(const unsigned char *w, const B *x, unsigned lane) {
    float value = 0.f;
    for (unsigned k = lane * 4; k < 640; k += 128) {
        const uint2 activation = lie_bf16_vector::load4(x + k);
        const float4 weights = mx_value4(w, k);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            value = __fmaf_rn(lie_bf16_vector::component(weights, j),
                              lie_bf16_vector::component(activation, j), value);
    }
    return reduce(value);
}
__device__ __forceinline__ void store_gate_up(lie_cuda_qwen4exp_q4_experts_args a,
                                              unsigned pair, unsigned row, int id,
                                              float gate, float up) {
    float value = 0.f;
    if (id < 0 || id > 512) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_ID);
    else if (id != 512) {
        value = swiglu(gate, up, a.swiglu_limit);
        if (!isfinite(gate) || !isfinite(up) || !isfinite(value) ||
            !isfinite(__bfloat162float(__float2bfloat16_rn(value)))) {
            atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_NUMERIC);
            value = 0.f;
        }
    }
    ((B *)a.activations.data)[(size_t)pair * 640 + row] = __float2bfloat16_rn(value);
}
template<bool F32>
__device__ __forceinline__ void store_down(lie_cuda_qwen4exp_q4_experts_args a,
                                          unsigned pair, unsigned row, int id, float value) {
    if (id < 0 || id > 512) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_ID);
    if (!isfinite(value) || (!F32 && !isfinite(__bfloat162float(__float2bfloat16_rn(value))))) {
        atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_NUMERIC);
        value = 0.f;
    }
    const size_t at = (size_t)pair * 2560 + row;
    if constexpr (F32) ((float *)a.output.data)[at] = value;
    else ((B *)a.output.data)[at] = __float2bfloat16_rn(value);
}
template<bool DecodeC1, bool AlignedWords = false>
__device__ __forceinline__ void gate_up_direct(lie_cuda_qwen4exp_q4_experts_args a) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned token = blockIdx.z, slot = blockIdx.y;
    if (a.upstream_status.data && *(const unsigned *)a.upstream_status.data) {
        if (!threadIdx.x) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_UPSTREAM);
        return;
    }
    const int id = ((const int *)a.expert_ids.data)[token * 11 + slot];
    float g = 0.f, u = 0.f;
    if (id >= 0 && id < 512) {
        const unsigned char *gate = (const unsigned char *)a.gate.encoded.data + ((size_t)id * 640 + row) * 1440;
        const unsigned char *up = (const unsigned char *)a.up.encoded.data + ((size_t)id * 640 + row) * 1440;
        const B *x = (const B *)a.x.data + (size_t)token * a.input_stride;
        for (unsigned k = lane * 4; k < 2560; k += 128) {
            const uint2 v = lie_bf16_vector::load4(x + k);
            const float4 gv = DecodeC1 ? q4_value4_decode_c1(gate, k) : q4_value4<AlignedWords>(gate, k);
            const float4 uv = DecodeC1 ? q4_value4_decode_c1(up, k) : q4_value4<AlignedWords>(up, k);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float xv = lie_bf16_vector::component(v, j);
                g = __fmaf_rn(lie_bf16_vector::component(gv, j), xv, g);
                u = __fmaf_rn(lie_bf16_vector::component(uv, j), xv, u);
            }
        }
        g = reduce(g); u = reduce(u);
    }
    if (!lane) store_gate_up(a, token * 11 + slot, row, id, g, u);
}
__global__ void gate_up(lie_cuda_qwen4exp_q4_experts_args a) {
    gate_up_direct<false>(a);
}
__global__ void gate_up_aligned_words(lie_cuda_qwen4exp_q4_experts_args a) {
    gate_up_direct<false, true>(a);
}
__global__ void gate_up_decode_c1(lie_cuda_qwen4exp_q4_experts_args a) {
    gate_up_direct<true>(a);
}
template<bool F32, bool DecodeC1>
__device__ __forceinline__ void down_direct(lie_cuda_qwen4exp_q4_experts_args a) {
    if (*(const unsigned *)a.status.data) return;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned token = blockIdx.z, slot = blockIdx.y;
    const int id = ((const int *)a.expert_ids.data)[token * 11 + slot];
    float value = 0.f;
    if (id >= 0 && id < 512) {
        const unsigned char *w = (const unsigned char *)a.down.encoded.data + ((size_t)id * 2560 + row) * 340;
        const B *x = (const B *)a.activations.data + ((size_t)token * 11 + slot) * 640;
        if constexpr (DecodeC1) {
            for (unsigned k = lane * 4; k < 640; k += 128) {
                const uint2 v = lie_bf16_vector::load4(x + k);
                const float4 wv = mx_value4_decode_c1(w, k);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    value = __fmaf_rn(lie_bf16_vector::component(wv, j),
                                      lie_bf16_vector::component(v, j), value);
            }
            value = reduce(value);
        } else {
            value = down_row(w, x, lane);
        }
    }
    if (!lane) store_down<F32>(a, token * 11 + slot, row, id, value);
}
template<bool F32> __global__ void down(lie_cuda_qwen4exp_q4_experts_args a) {
    down_direct<F32, false>(a);
}
__global__ void down_decode_c1(lie_cuda_qwen4exp_q4_experts_args a) {
    down_direct<true, true>(a);
}

/* Partition each route item into groups of four. Reuse each weight packet
 * across tokens and keep each output row's original lane and reduction order. */
constexpr unsigned grouped_rows = LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE;
constexpr unsigned baseline_groups_per_item = 4;
struct grouped_route {
    int expert, live;
    unsigned pairs[grouped_rows];
};
template<unsigned GroupsPerItem>
__device__ __forceinline__ grouped_route read_route(const int *items, const int *counts,
                                                    const int *members) {
    grouped_route route{};
    const unsigned item = blockIdx.y / GroupsPerItem;
    const unsigned offset = (blockIdx.y % GroupsPerItem) * grouped_rows;
    if (item >= (unsigned)counts[0]) return route;
    const int *entry = items + (size_t)item * 3;
    route.live = min((int)grouped_rows, entry[2] - (int)offset);
    route.expert = entry[0];
    #pragma unroll
    for (int i = 0; i < (int)grouped_rows; ++i)
        if (i < route.live) route.pairs[i] = members[entry[1] + offset + i];
    return route;
}
template<unsigned GroupsPerItem, unsigned OutputsPerWarp, bool AlignedWords = false>
__global__ void gate_up_grouped(lie_cuda_qwen4exp_q4_experts_args a,
                                const int *items, const int *counts, const int *members) {
    const bool upstream_fault = a.upstream_status.data && *(const unsigned *)a.upstream_status.data;
    if (upstream_fault || counts[2]) {
        if (!blockIdx.x && !blockIdx.y && !threadIdx.x)
            atomicOr((unsigned *)a.status.data, upstream_fault ? (unsigned)LIE_Q4_EXPERT_UPSTREAM :
                                                                 (unsigned)LIE_Q4_EXPERT_ID);
        return;
    }
    const grouped_route route = read_route<GroupsPerItem>(items, counts, members);
    if (route.live <= 0) return;
    constexpr unsigned warps = 4;
    const unsigned row = blockIdx.x * (warps * OutputsPerWarp) + threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    float g[OutputsPerWarp][grouped_rows]{}, u[OutputsPerWarp][grouped_rows]{};
    if (route.expert < 512) {
        const unsigned char *gate = (const unsigned char *)a.gate.encoded.data +
                                     ((size_t)route.expert * 640 + row) * 1440;
        const unsigned char *up = (const unsigned char *)a.up.encoded.data +
                                   ((size_t)route.expert * 640 + row) * 1440;
        for (unsigned k = lane * 4; k < 2560; k += 128) {
            float4 gv[OutputsPerWarp], uv[OutputsPerWarp];
            #pragma unroll
            for (unsigned output = 0; output < OutputsPerWarp; ++output) {
                gv[output] = q4_value4<AlignedWords>(gate + output * warps * 1440, k);
                uv[output] = q4_value4<AlignedWords>(up + output * warps * 1440, k);
            }
            #pragma unroll
            for (int i = 0; i < (int)grouped_rows; ++i) if (i < route.live) {
                const B *x = (const B *)a.x.data + (size_t)(route.pairs[i] / 11) * a.input_stride;
                const uint2 v = lie_bf16_vector::load4(x + k);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float xv = lie_bf16_vector::component(v, j);
                    #pragma unroll
                    for (unsigned output = 0; output < OutputsPerWarp; ++output) {
                        g[output][i] = __fmaf_rn(lie_bf16_vector::component(gv[output], j), xv, g[output][i]);
                        u[output][i] = __fmaf_rn(lie_bf16_vector::component(uv[output], j), xv, u[output][i]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (unsigned output = 0; output < OutputsPerWarp; ++output) {
        #pragma unroll
        for (int i = 0; i < (int)grouped_rows; ++i) if (i < route.live) {
            const float gate = reduce(g[output][i]), up = reduce(u[output][i]);
            if (!lane) store_gate_up(a, route.pairs[i], row + output * warps, route.expert, gate, up);
        }
    }
}

/* Adjacent output groups consume the same activations. Each output
 * keeps the original lane assignment, FMA order and warp reduction. */
template<unsigned GroupsPerItem, unsigned OutputsPerWarp>
__global__ void down_grouped(lie_cuda_qwen4exp_q4_experts_args a,
                             const int *items, const int *counts, const int *members) {
    if (*(const unsigned *)a.status.data) return;
    const grouped_route route = read_route<GroupsPerItem>(items, counts, members);
    if (route.live <= 0) return;
    constexpr unsigned warps = 4;
    const unsigned row = blockIdx.x * (warps * OutputsPerWarp) + threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    float value[OutputsPerWarp][grouped_rows]{};
    if (route.expert < 512) {
        const unsigned char *w = (const unsigned char *)a.down.encoded.data +
                                  ((size_t)route.expert * 2560 + row) * 340;
        for (unsigned k = lane * 4; k < 640; k += 128) {
            float4 weights[OutputsPerWarp];
            #pragma unroll
            for (unsigned output = 0; output < OutputsPerWarp; ++output)
                weights[output] = mx_value4(w + output * warps * 340, k);
            #pragma unroll
            for (int i = 0; i < (int)grouped_rows; ++i) if (i < route.live) {
                const B *x = (const B *)a.activations.data + (size_t)route.pairs[i] * 640;
                const uint2 activation = lie_bf16_vector::load4(x + k);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float component = lie_bf16_vector::component(activation, j);
                    #pragma unroll
                    for (unsigned output = 0; output < OutputsPerWarp; ++output)
                        value[output][i] = __fmaf_rn(lie_bf16_vector::component(weights[output], j),
                                                     component, value[output][i]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned output = 0; output < OutputsPerWarp; ++output) {
        #pragma unroll
        for (int i = 0; i < (int)grouped_rows; ++i) if (i < route.live) {
            const float result = reduce(value[output][i]);
            if (!lane) store_down<false>(a, route.pairs[i], row + output * warps, route.expert, result);
        }
    }
}
// Four live routes fill the first half of the m16n8k16 output tile.
// Weight decoding and the BF16 output boundary remain the same as the
// scalar route. The matrix instruction changes FP32 accumulation order.
__global__ void down_grouped_mma(lie_cuda_qwen4exp_q4_experts_args a,
                                 const int *items, const int *counts, const int *members) {
    const unsigned lane = threadIdx.x & 31;
    unsigned status = lane == 0 ? *(const unsigned *)a.status.data : 0;
    if (__shfl_sync(0xffffffffu, status, 0)) return;
    const grouped_route route = read_route<baseline_groups_per_item>(items, counts, members);
    if (route.live <= 0) return;

    constexpr unsigned tile = 16, row_bytes = 340;
    const unsigned row = blockIdx.x * 64 + (threadIdx.x / 32) * tile;
    const unsigned group = lane / 4, thread = lane % 4;
    const unsigned token = 2 * thread;
    float acc[4] = {};
    if (route.expert < 512) {
        const unsigned char *weights = (const unsigned char *)a.down.encoded.data +
            ((size_t)route.expert * 2560 + row) * row_bytes;
        const unsigned char *first = weights + group * row_bytes;
        const unsigned char *second = first + 8 * row_bytes;
        const B *activations = (const B *)a.activations.data;
        const B *x = group < route.live ? activations + (size_t)route.pairs[group] * 640 : nullptr;
        bool fallback = false;
        for (unsigned k = 0; k < 640; k += 16) {
            const unsigned i = k + 2 * thread;
            const unsigned a0 = mx_bf16_pair(first, i, fallback);
            const unsigned a1 = mx_bf16_pair(second, i, fallback);
            const unsigned a2 = mx_bf16_pair(first, i + 8, fallback);
            const unsigned a3 = mx_bf16_pair(second, i + 8, fallback);
            const unsigned b0 = x ? lie_bf16_vector::load2(x + i) : 0;
            const unsigned b1 = x ? lie_bf16_vector::load2(x + i + 8) : 0;
            fallback |= unsupported_bf16(b0) || unsupported_bf16(b0 >> 16) ||
                        unsupported_bf16(b1) || unsupported_bf16(b1 >> 16);
            mma(acc, a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (unsigned col = 0; col < 2; ++col)
            if (token + col < route.live)
                fallback |= !isfinite(bf(acc[col])) || !isfinite(bf(acc[2 + col]));
        if (__any_sync(0xffffffffu, fallback)) {
            for (unsigned col = 0; col < route.live; ++col) {
                const unsigned pair = route.pairs[col];
                const B *input = activations + (size_t)pair * 640;
                for (unsigned channel = 0; channel < tile; ++channel) {
                    const float value = down_row(weights + channel * row_bytes, input, lane);
                    if (!lane) store_down<false>(a, pair, row + channel, route.expert, value);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (unsigned col = 0; col < 2; ++col)
        if (token + col < route.live) {
            const unsigned pair = route.pairs[token + col];
            store_down<false>(a, pair, row + group, route.expert, acc[col]);
            store_down<false>(a, pair, row + group + 8, route.expert, acc[2 + col]);
        }
}
template<unsigned OutputsPerWarp>
void launch_grouped_down(const lie_cuda_qwen4exp_q4_experts_args &a,
                         const lie_cuda_expert_plan &plan, unsigned max_items) {
    const auto stream = static_cast<cudaStream_t>(a.stream);
    const auto *items = static_cast<const int *>(plan.items.data);
    const auto *counts = static_cast<const int *>(plan.counts.data);
    const auto *members = static_cast<const int *>(plan.members.data);
    constexpr unsigned x_blocks = 640 / OutputsPerWarp;
    if (plan.route_tile == LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE)
        down_grouped<1, OutputsPerWarp><<<dim3(x_blocks, max_items), 128, 0, stream>>>(a, items, counts, members);
    else
        down_grouped<baseline_groups_per_item, OutputsPerWarp>
            <<<dim3(x_blocks, max_items * baseline_groups_per_item), 128, 0, stream>>>(a, items, counts, members);
}
lie_status launched(lie_error *e) {
    cudaError_t c = cudaGetLastError();
    if (c == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "CUDA original Q4 experts failed: %s; drain queue", cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
}
extern "C" lie_status lie_cuda_qwen4exp_q4_gate_up_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, bool aligned_words, lie_error *e) {
    const dim3 grid(160, 11, a->rows);
    const auto stream = static_cast<cudaStream_t>(a->stream);
    if (aligned_words) gate_up_aligned_words<<<grid, 128, 0, stream>>>(*a);
    else gate_up<<<grid, 128, 0, stream>>>(*a);
    return launched(e);
}
extern "C" lie_status lie_cuda_qwen4exp_q4_down_kernel(const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    const dim3 grid(640, 11, a->rows);
    if (a->output_f32) down<true><<<grid, 128, 0, (cudaStream_t)a->stream>>>(*a);
    else down<false><<<grid, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return launched(e);
}
extern "C" lie_status lie_cuda_qwen4exp_q4_decode_c1_kernels(
    const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    const auto stream = static_cast<cudaStream_t>(a->stream);
    gate_up_decode_c1<<<dim3(160, 11), 128, 0, stream>>>(*a);
    const lie_status status = launched(e);
    if (status != LIE_OK) return status;
    down_decode_c1<<<dim3(640, 11), 128, 0, stream>>>(*a);
    return launched(e);
}
extern "C" lie_status lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *plan,
    uint32_t max_items, lie_cuda_q4_gate_up_variant variant, lie_error *e) {
    const auto stream = static_cast<cudaStream_t>(a->stream);
    const auto *items = static_cast<const int *>(plan->items.data);
    const auto *counts = static_cast<const int *>(plan->counts.data);
    const auto *members = static_cast<const int *>(plan->members.data);
    if (variant == LIE_CUDA_Q4_GATE_UP_PAIRED_WORDS)
        gate_up_grouped<baseline_groups_per_item, 2, true>
            <<<dim3(80, max_items * baseline_groups_per_item), 128, 0, stream>>>(*a, items, counts, members);
    else if (variant == LIE_CUDA_Q4_GATE_UP_PAIRED)
        gate_up_grouped<baseline_groups_per_item, 2>
            <<<dim3(80, max_items * baseline_groups_per_item), 128, 0, stream>>>(*a, items, counts, members);
    else if (plan->route_tile == LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE)
        gate_up_grouped<1, 1><<<dim3(160, max_items), 128, 0, stream>>>(*a, items, counts, members);
    else
        gate_up_grouped<baseline_groups_per_item, 1><<<dim3(160, max_items * baseline_groups_per_item), 128, 0, stream>>>(
            *a, items, counts, members);
    return launched(e);
}
extern "C" lie_status lie_cuda_qwen4exp_q4_down_grouped_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *plan,
    uint32_t max_items, lie_cuda_q4_down_variant variant, lie_error *e) {
    if (variant == LIE_CUDA_Q4_DOWN_MMA)
        down_grouped_mma<<<dim3(40, max_items * baseline_groups_per_item), 128, 0,
                           (cudaStream_t)a->stream>>>(*a, (const int *)plan->items.data,
                           (const int *)plan->counts.data, (const int *)plan->members.data);
    else if (variant == LIE_CUDA_Q4_DOWN_PAIRED) launch_grouped_down<2>(*a, *plan, max_items);
    else launch_grouped_down<1>(*a, *plan, max_items);
    return launched(e);
}
