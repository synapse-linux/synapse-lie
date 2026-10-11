// SPDX-License-Identifier: MIT
// Qwen4Exp grouped MoE hyper-connection write-back, adapted from the
// TensorFold v0.6.1 source expression in kernels/qwen/flash_next/v1/hc.py.
#include "cuda_qwen4exp_hc_internal.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {
using B = __nv_bfloat16;
constexpr unsigned HIDDEN = 2560u, STREAMS = 4u, ROUTES = 11u;
constexpr unsigned ROUTED = 10u, LOGITS = 513u, TILES = 8u;

__device__ __forceinline__ B round_bf16(float value) {
    return __float2bfloat16_rn(value);
}
__device__ __forceinline__ float as_float(B value) {
    return __bfloat162float(value);
}

__global__ void grouped_writeback(lie_cuda_qwen4exp_hc_grouped_args a) {
    const unsigned row = blockIdx.x, thread = threadIdx.x;
    if (*(const unsigned *)a.fault.data) return;

    __shared__ B shared_scale;
    if (thread == 0) {
        const float logit = as_float(round_bf16(
            ((const float *)a.logits.data)[(uint64_t)row * LOGITS + LOGITS - 1u]));
        const float sigmoid = 1.0f / (1.0f + expf(-logit));
        shared_scale = round_bf16(sigmoid);
    }
    __syncthreads();

    const B *expert_outputs = (const B *)a.expert_outputs.data;
    const float *weights = (const float *)a.route_weights.data;
    B branch[TILES][4];
    for (unsigned tile = 0; tile < TILES; ++tile) {
        const unsigned d = tile * 512u + thread * 4u;
        float routed[4] = {0.f, 0.f, 0.f, 0.f};
        if (d < HIDDEN) {
            for (unsigned route = 0; route < ROUTED; ++route) {
                const float weight = weights[(uint64_t)row * ROUTES + route];
                const B *y = expert_outputs + ((uint64_t)row * ROUTES + route) * HIDDEN + d;
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    routed[j] = __fmaf_rn(as_float(y[j]), weight, routed[j]);
            }
            const B *shared_y = expert_outputs +
                ((uint64_t)row * ROUTES + ROUTED) * HIDDEN + d;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const B routed_bf16 = round_bf16(routed[j]);
                const B shared_bf16 = round_bf16(as_float(shared_y[j]) * as_float(shared_scale));
                branch[tile][j] = round_bf16(as_float(routed_bf16) + as_float(shared_bf16));
            }
        } else {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) branch[tile][j] = round_bf16(0.f);
        }
    }

    __shared__ float warp_sums[TILES * 4u];
    const unsigned lane = thread & 31u, warp = thread >> 5u;
    B *hout = (B *)a.hout.data;
    const B *h = (const B *)a.h.data;
    const B *inject = (const B *)a.inject.data;
    const unsigned chunks = HIDDEN / 256u;
    for (unsigned stream = 0; stream < STREAMS; ++stream) {
        float values[TILES][4];
        const B injection = inject[(uint64_t)row * STREAMS + stream];
        for (unsigned tile = 0; tile < TILES; ++tile) {
            const unsigned d = tile * 512u + thread * 4u;
            B result[4];
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned column = d + j;
                result[j] = round_bf16(0.f);
                if (column < HIDDEN) {
                    const uint64_t offset = ((uint64_t)row * STREAMS + stream) * HIDDEN + column;
                    const B product = round_bf16(as_float(branch[tile][j]) * as_float(injection));
                    result[j] = round_bf16(as_float(h[offset]) + as_float(product));
                    hout[offset] = result[j];
                }
                values[tile][j] = as_float(result[j]);
            }

            float sum = __fmul_rn(values[tile][1], values[tile][1]);
            sum = __fmaf_rn(values[tile][0], values[tile][0], sum);
            sum = __fmaf_rn(values[tile][2], values[tile][2], sum);
            sum = __fmaf_rn(values[tile][3], values[tile][3], sum);
            for (unsigned offset = 16u; offset; offset >>= 1u)
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, offset));
            if (!lane) warp_sums[tile * 4u + warp] = sum;
        }
        __syncthreads();
        for (unsigned chunk = thread; chunk < chunks; chunk += blockDim.x) {
            ((float *)a.pss.data)[((uint64_t)row * chunks + chunk) * STREAMS + stream] =
                __fadd_rn(warp_sums[chunk * 2u], warp_sums[chunk * 2u + 1u]);
        }
        __syncthreads();
    }
}

lie_status backend_error(cudaError_t status, lie_error *e) {
    if (status == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
        "Qwen4Exp grouped HC enqueue failed: %s", cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_hc_grouped_kernel(
    const lie_cuda_qwen4exp_hc_grouped_args *a, lie_error *e) {
    grouped_writeback<<<a->rows, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return backend_error(cudaGetLastError(), e);
}
