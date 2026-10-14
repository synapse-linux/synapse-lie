// SPDX-License-Identifier: MIT AND Apache-2.0
// Spark HC upmix stage/epilogue adapted to original Antirez Q8_0/F16 weights.
// Reference: feature/dgx-spark 89eb38d9, hc_prefill_upmix.cu; TensorFold
// v0.6.1 17c73e189f5e6a5304cda7ea37f086f9c49b4788, hc_upmix.py.
// Retain third_party/tensorfold-v061-path/LICENSE and NOTICE (Apache-2.0).
// Q8 component expansion and three-stage prefetch: LIE q8_0_mm.cu (MIT).
#include "cuda_qwen4exp_hc_readout_internal.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace {
using B = __nv_bfloat16;
namespace wmma = nvcuda::wmma;
constexpr int BK = 64, LOW = 320, HIDDEN = 2560, STREAMS = 4;
constexpr int WIDE = HIDDEN * STREAMS, ROW_BYTES = LOW / 32 * 34;

__device__ __forceinline__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
template<int BYTES>
__device__ __forceinline__ void copy_async(void *to, const void *from, bool valid) {
    const unsigned shared = (unsigned)__cvta_generic_to_shared(to);
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::
        "r"(shared), "l"(from), "n"(BYTES), "r"(valid ? BYTES : 0) : "memory");
}
__device__ __forceinline__ void wait_stage(int queued) {
    if (queued >= 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (queued == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<bool Q8, int BM, int BN, int THREADS>
__device__ __forceinline__ void queue_stage(
    const lie_cuda_qwen4exp_hc_readout_args &a, B *sx, uint8_t *raw,
    int stream, int k0, int stage) {
    for (int at = threadIdx.x; at < BM * BK / 8; at += THREADS) {
        const uint32_t row = blockIdx.y * BM + (uint32_t)(at / (BK / 8));
        const B *source = row < a.rows ? (const B *)a.activations.data +
            (size_t)row * LOW + k0 + at % (BK / 8) * 8 : (const B *)a.activations.data;
        copy_async<16>(sx + (size_t)stage * BM * BK + at * 8, source, row < a.rows);
    }
    if constexpr (Q8) {
        for (int at = threadIdx.x; at < BN * 17; at += THREADS) {
            const uint32_t row = (uint32_t)stream * HIDDEN + blockIdx.x * BN +
                                 (uint32_t)(at / 17);
            const uint8_t *source = (const uint8_t *)a.up.encoded.data +
                (size_t)row * ROW_BYTES + k0 / 32 * 34 + at % 17 * 4;
            copy_async<4>(raw + (size_t)stage * BN * 68 + at / 17 * 68 + at % 17 * 4,
                          source, true);
        }
    } else {
        // Original F16 bytes are staged directly, without a derived weight
        // arena. Two stages retain Spark upmix's large tile on GB10.
        for (int at = threadIdx.x; at < BN * BK / 8; at += THREADS) {
            const uint32_t row = (uint32_t)stream * HIDDEN + blockIdx.x * BN +
                                 (uint32_t)(at / (BK / 8));
            const __half *source = (const __half *)a.up.encoded.data +
                (size_t)row * LOW + k0 + at % (BK / 8) * 8;
            copy_async<16>((__half *)raw + (size_t)stage * BN * BK + at * 8,
                           source, true);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool Q8, int BM, int BN, int WARPS, bool PIPELINED>
__global__ void upmix(lie_cuda_qwen4exp_hc_readout_args a) {
    constexpr int STAGES = Q8 ? 3 : 2, PLANES = Q8 ? 3 : 2;
    constexpr int THREADS = WARPS * 32, DEPTH = PIPELINED ? STAGES : 1;
    constexpr int NT = BN / 16, FRAGMENTS = BM / 16 * NT / WARPS;
    constexpr int VALUES = FRAGMENTS * 8;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const uint32_t row0 = blockIdx.y * BM, dim0 = blockIdx.x * BN;
    extern __shared__ __align__(32) unsigned char shared[];
    B *sx = (B *)shared;
    B *whi = sx + DEPTH * BM * BK;
    B *wlo = whi + BN * BK, *wlo2 = Q8 ? wlo + BN * BK : nullptr;
    uint8_t *raw = (uint8_t *)(whi + PLANES * BN * BK);
    __shared__ __align__(32) float staged[WARPS * 16 * 16];
    __shared__ unsigned native_fallback[BN / 64];
    float total[VALUES] = {};

    // Preserve stream order and the BF16 boundaries of the separate native/Q8
    // projection -> sigmoid -> product -> FP32 stream reduction path.
    for (int stream = 0; stream < STREAMS; ++stream) {
        if constexpr (!Q8) {
            if (tid < BN / 64) native_fallback[tid] = 0u;
            __syncthreads();
        }
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FRAGMENTS];
        for (int t = 0; t < FRAGMENTS; ++t) wmma::fill_fragment(acc[t], 0.f);
        int next = 0, queued = 0;
        if constexpr (PIPELINED) {
            while (next < LOW / BK && queued < STAGES) {
                queue_stage<Q8, BM, BN, THREADS>(a, sx, raw, stream, next * BK, next % STAGES);
                ++next; ++queued;
            }
        }
        for (int block = 0; block < LOW / BK; ++block) {
            const int k0 = block * BK, stage = PIPELINED ? block % STAGES : 0;
            B *xt = sx + (size_t)stage * BM * BK;
            if constexpr (PIPELINED) {
                wait_stage(queued);
                __syncthreads();
            } else {
                for (int at = tid; at < BM * BK; at += THREADS) {
                    const uint32_t row = row0 + (uint32_t)(at / BK);
                    xt[at] = row < a.rows ? ((const B *)a.activations.data)[
                        (size_t)row * LOW + k0 + at % BK] : __float2bfloat16_rn(0.f);
                }
            }
            for (int at = tid; at < BN * BK; at += THREADS) {
                const int col = at % BK;
                float value;
                if constexpr (Q8) {
                    const uint8_t *weight;
                    if constexpr (PIPELINED)
                        weight = raw + (size_t)stage * BN * 68 + at / BK * 68 + col / 32 * 34;
                    else
                        weight = (const uint8_t *)a.up.encoded.data +
                            ((size_t)stream * HIDDEN + dim0 + at / BK) * ROW_BYTES +
                            (k0 + col) / 32 * 34;
                    const float scale = __half2float(*reinterpret_cast<const __half *>(weight));
                    value = scale * (float)((const int8_t *)(weight + 2))[col % 32];
                } else {
                    const __half *weight;
                    if constexpr (PIPELINED)
                        weight = (const __half *)raw + (size_t)stage * BN * BK + at;
                    else
                        weight = (const __half *)a.up.encoded.data +
                            ((size_t)stream * HIDDEN + dim0 + at / BK) * LOW + k0 + col;
                    value = __half2float(*weight);
                    // Match the native dense operator's exceptional-value
                    // recomputation independently for each source N64 tile.
                    if (!isfinite(value)) atomicOr(&native_fallback[at / (64 * BK)], 1u);
                }
                const B hi = __float2bfloat16_rn(value);
                const float residual = value - __bfloat162float(hi);
                const B lo = __float2bfloat16_rn(residual);
                whi[at] = hi; wlo[at] = lo;
                if constexpr (Q8)
                    wlo2[at] = __float2bfloat16_rn(residual - __bfloat162float(lo));
            }
            __syncthreads();
#pragma unroll
            for (int kb = 0; kb < BK; kb += 16) {
                for (int t = 0; t < FRAGMENTS; ++t) {
                    const int tile = warp + WARPS * t, mi = tile / NT, ni = tile % NT;
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> x;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, B, wmma::col_major> hi, lo, lo2;
                    wmma::load_matrix_sync(x, xt + mi * 16 * BK + kb, BK);
                    wmma::load_matrix_sync(hi, whi + ni * 16 * BK + kb, BK);
                    wmma::load_matrix_sync(lo, wlo + ni * 16 * BK + kb, BK);
                    wmma::mma_sync(acc[t], x, hi, acc[t]);
                    wmma::mma_sync(acc[t], x, lo, acc[t]);
                    if constexpr (Q8) {
                        wmma::load_matrix_sync(lo2, wlo2 + ni * 16 * BK + kb, BK);
                        wmma::mma_sync(acc[t], x, lo2, acc[t]);
                    }
                }
            }
            __syncthreads();
            if constexpr (PIPELINED) {
                --queued;
                if (next < LOW / BK) {
                    queue_stage<Q8, BM, BN, THREADS>(a, sx, raw, stream,
                        next * BK, next % STAGES);
                    ++next; ++queued;
                }
            }
        }
        for (int t = 0; t < FRAGMENTS; ++t) {
            const int tile = warp + WARPS * t, mi = tile / NT, ni = tile % NT;
            float *slot = staged + warp * 16 * 16;
            wmma::store_matrix_sync(slot, acc[t], 16, wmma::mem_row_major);
            __syncwarp();
            if constexpr (!Q8) {
                if (native_fallback[ni / 4]) {
                    // The ordinary F16 projection has no split for N10240.
                    // Reproduce its source FMA and warp reduction exactly.
                    for (int at = 0; at < 256; ++at) {
                        const uint32_t row = row0 + mi * 16 + at / 16;
                        const uint32_t dim = dim0 + ni * 16 + at % 16;
                        float value = 0.f;
                        if (row < a.rows) for (int k = lane; k < LOW; k += 32)
                            value = fmaf(__bfloat162float(((const B *)a.activations.data)[
                                (size_t)row * LOW + k]),
                                __half2float(((const __half *)a.up.encoded.data)[
                                ((size_t)stream * HIDDEN + dim) * LOW + k]), value);
                        for (int offset = 16; offset; offset >>= 1)
                            value += __shfl_down_sync(0xffffffffu, value, offset);
                        if (!lane) slot[at] = value;
                    }
                    __syncwarp();
                }
            }
            for (int at = lane, item = 0; at < 256; at += 32, ++item) {
                const uint32_t row = row0 + mi * 16 + at / 16;
                const uint32_t dim = dim0 + ni * 16 + at % 16;
                if (row < a.rows) {
                    const float projected = bf(slot[at]);
                    if (a.up_output.data)
                        ((B *)a.up_output.data)[(size_t)row * WIDE + stream * HIDDEN + dim] =
                            __float2bfloat16_rn(projected);
                    const float gate = bf(1.f / (1.f + expf(-projected)));
                    const float normalized = __bfloat162float(((const B *)a.normed.data)[
                        (size_t)row * WIDE + stream * HIDDEN + dim]);
                    total[t * 8 + item] = __fadd_rn(total[t * 8 + item], bf(gate * normalized));
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for (int t = 0; t < FRAGMENTS; ++t) {
        const int tile = warp + WARPS * t, mi = tile / NT, ni = tile % NT;
        for (int at = lane, item = 0; at < 256; at += 32, ++item) {
            const uint32_t row = row0 + mi * 16 + at / 16;
            const uint32_t dim = dim0 + ni * 16 + at % 16;
            if (row < a.rows)
                ((B *)a.mixed.data)[(size_t)row * HIDDEN + dim] =
                    __float2bfloat16_rn(__fdiv_rn(total[t * 8 + item], (float)STREAMS));
        }
    }
}

lie_status backend(cudaError_t s, lie_error *e) {
    if (s == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
        "Qwen4Exp source HC Tensor Core upmix failed: %s", cudaGetErrorString(s));
    return LIE_BACKEND_FAILED;
}
template<bool Q8, int BM, int BN, int WARPS, bool PIPELINED>
lie_status launch(const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    constexpr int STAGES = Q8 ? 3 : 2, PLANES = Q8 ? 3 : 2;
    constexpr size_t bytes = ((PIPELINED ? STAGES : 1) * BM * BK + PLANES * BN * BK) *
        sizeof(B) + (PIPELINED ? STAGES * BN * (Q8 ? 68 : BK * sizeof(__half)) : 0);
    constexpr size_t static_bytes = WARPS * 16 * 16 * sizeof(float) + BN / 64 * sizeof(unsigned);
    if constexpr (bytes + static_bytes > 48u * 1024u) {
        static thread_local bool configured = false;
        if (!configured) {
            const cudaError_t s = cudaFuncSetAttribute(upmix<Q8, BM, BN, WARPS, PIPELINED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
            if (s != cudaSuccess) {
                (void)cudaGetLastError();
                // The small tile fits the default shared limit and retains
                // Tensor Core arithmetic and the fused epilogue.
                if constexpr (BM > 16 || BN > 64)
                    return launch<Q8, 16, 64, 4, PIPELINED>(a, e);
                else if constexpr (PIPELINED)
                    return launch<Q8, 16, 64, 4, false>(a, e);
                else return backend(s, e);
            }
            configured = true;
        }
    }
    upmix<Q8, BM, BN, WARPS, PIPELINED><<<dim3(HIDDEN / BN, (a->rows + BM - 1u) / BM),
        WARPS * 32, bytes, (cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(), e);
}
}

template<bool Q8>
static lie_status dispatch(const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    const bool aligned = (uintptr_t)a->activations.data % 16u == 0u &&
                         (uintptr_t)a->up.encoded.data % (Q8 ? 4u : 16u) == 0u;
    if (a->rows > 16u)
        return aligned ? launch<Q8, 32, 128, 8, true>(a, e) :
                         launch<Q8, 32, 128, 8, false>(a, e);
    return aligned ? launch<Q8, 16, 64, 4, true>(a, e) :
                     launch<Q8, 16, 64, 4, false>(a, e);
}

extern "C" lie_status lie_cuda_qwen4exp_hc_q8_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    return dispatch<true>(a, e);
}

extern "C" lie_status lie_cuda_qwen4exp_hc_f16_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    return dispatch<false>(a, e);
}
