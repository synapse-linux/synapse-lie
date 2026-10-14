// SPDX-License-Identifier: MIT
// Qwen4Exp HC readout adapted from TensorFold v0.6.1 hc.py and
// qwen/flash_next/v1/prefill_hc.py; source pin is recorded in third_party.
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "hc_reduce.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {
using B = __nv_bfloat16;
constexpr unsigned HIDDEN = 2560u, STREAMS = 4u, WIDE = HIDDEN * STREAMS;
constexpr unsigned LOW = 320u, PSS_CHUNKS = HIDDEN / 256u;

__device__ __forceinline__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float load_norm(const lie_cuda_qwen4exp_tensor_view &v,
                                           uint64_t index) {
    if (v.type == LIE_GGUF_F32) return ((const float *)v.encoded.data)[index];
    if (v.type == LIE_GGUF_F16)
        return __half2float(((const __half *)v.encoded.data)[index]);
    if (v.type == LIE_GGUF_BF16)
        return __bfloat162float(((const B *)v.encoded.data)[index]);
    const uint8_t *block = (const uint8_t *)v.encoded.data + (index / 32u) * 34u;
    const uint16_t scale_bits = *(const uint16_t *)block;
    const float scale = __half2float(__ushort_as_half(scale_bits));
    const int8_t q = ((const int8_t *)(block + 2u))[index % 32u];
    return scale * (float)q;
}
__device__ __forceinline__ float sigmoid_bf(float x) {
    const float input = bf(x);
    return bf(1.f / (1.f + expf(-input)));
}
lie_status backend(cudaError_t status, lie_error *e, const char *name) {
    if (status == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "%s: %s",
        name, cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}

__global__ void normed(lie_cuda_qwen4exp_hc_readout_args a) {
    const unsigned row = blockIdx.x, thread = threadIdx.x;
    __shared__ float inverse[STREAMS];
    if (thread < STREAMS) {
        float total = 0.f;
        for (unsigned c = 0; c < PSS_CHUNKS; ++c)
            total = __fadd_rn(total, ((const float *)a.pss.data)[
                ((uint64_t)row * PSS_CHUNKS + c) * STREAMS + thread]);
        inverse[thread] = lie_hc_reduction::inverse_rms(
            total, 1.f / (float)HIDDEN, a.epsilon);
    }
    __syncthreads();
    const B *h = (const B *)a.h.data;
    B *output = (B *)a.normed.data;
    for (unsigned i = thread; i < WIDE; i += blockDim.x) {
        const unsigned stream = i / HIDDEN;
        const float value = __fmul_rn(__fmul_rn(
            __bfloat162float(h[(uint64_t)row * WIDE + i]), inverse[stream]),
            load_norm(a.norm, i));
        output[(uint64_t)row * WIDE + i] = __float2bfloat16_rn(value);
    }
}

__global__ void down_activation(lie_cuda_qwen4exp_hc_readout_args a) {
    const unsigned row = blockIdx.x, thread = threadIdx.x;
    const float *down = (const float *)a.down_logits.data;
    const float *inject = (const float *)a.inject_logits.data;
    B *activation = (B *)a.activations.data;
    B *gates = (B *)a.injection.data;
    for (unsigned i = thread; i < LOW; i += blockDim.x) {
        const float value = bf(__fdiv_rn(down[(uint64_t)row * LOW + i],
                                        (float)STREAMS));
        activation[(uint64_t)row * LOW + i] =
            __float2bfloat16_rn(value / (1.f + expf(-value)));
    }
    if (a.has_inject) {
        for (unsigned s = thread; s < STREAMS; s += blockDim.x) {
            const float value = bf(__fdiv_rn(inject[(uint64_t)row * STREAMS + s],
                                            (float)STREAMS));
            const float gate = sigmoid_bf(value);
            gates[(uint64_t)row * STREAMS + s] = __float2bfloat16_rn(2.f * gate);
        }
    }
}

__global__ void mix(lie_cuda_qwen4exp_hc_readout_args a) {
    const unsigned row = blockIdx.x, thread = threadIdx.x;
    const B *up = (const B *)a.up_output.data;
    const B *normed_input = (const B *)a.normed.data;
    B *output = (B *)a.mixed.data;
    for (unsigned d = thread; d < HIDDEN; d += blockDim.x) {
        float total = 0.f;
        for (unsigned s = 0; s < STREAMS; ++s) {
            const uint64_t index = (uint64_t)row * WIDE + (uint64_t)s * HIDDEN + d;
            const float gate = sigmoid_bf(__bfloat162float(up[index]));
            const float product = bf(gate * __bfloat162float(normed_input[index]));
            total = __fadd_rn(total, product);
        }
        output[(uint64_t)row * HIDDEN + d] =
            __float2bfloat16_rn(__fdiv_rn(total, (float)STREAMS));
    }
}
}

extern "C" lie_status lie_cuda_qwen4exp_hc_readout_normed_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    normed<<<a->rows, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(), e, "Qwen4Exp HC normed enqueue failed");
}
extern "C" lie_status lie_cuda_qwen4exp_hc_readout_act_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    down_activation<<<a->rows, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(), e, "Qwen4Exp HC activation enqueue failed");
}
extern "C" lie_status lie_cuda_qwen4exp_hc_readout_mix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    mix<<<a->rows, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(), e, "Qwen4Exp HC mix enqueue failed");
}
