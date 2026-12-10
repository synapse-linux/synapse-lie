// SPDX-License-Identifier: MIT AND Apache-2.0
// Fixed QSA and shared-down cells of LIE 7382bac210's q8_vector_full_grid_pair_store_prefill.
// Retains TensorFold v0.6.1 transport, stage lifetime and MMA ordering.
// See third_party/tensorfold-v061-path/{LICENSE,NOTICE} and TensorFold-LICENSE.
#include "cuda_spark_q8_qsa_prefill.h"
#include "iq2_pair_rne.cuh"
#include "spark_decode_tile.cuh"

namespace {
constexpr unsigned M = LIE_SPARK_QSA_M;
constexpr unsigned TileRows = LIE_SPARK_QSA_TILE, TileColumns = LIE_SPARK_QSA_TILE;
constexpr unsigned KBlock = 64, Threads = 256, Warps = Threads / 32;
constexpr unsigned ActivationBytes = TileRows * KBlock * sizeof(__nv_bfloat16);
constexpr unsigned CodeBytes = TileColumns * KBlock, ScaleBytes = TileColumns * 4;
constexpr unsigned StageBytes = ActivationBytes + CodeBytes + ScaleBytes;
static_assert(M % TileRows == 0);
static_assert(2 * StageBytes == 50176);
using Tile = lie_spark_decode::tile16<true, TileColumns / Warps / 8>;

template<unsigned N, unsigned K>
__device__ __forceinline__ void stage(
    const __nv_bfloat16 *input, const unsigned char *codes, const uint16_t *scales,
    unsigned char *buffer, unsigned m0, unsigned n0, unsigned k0) {
    auto *x = reinterpret_cast<__nv_bfloat16 *>(buffer);
    auto *q = buffer + ActivationBytes;
    auto *d = reinterpret_cast<uint32_t *>(q + CodeBytes);
    for (unsigned index = threadIdx.x; index < TileRows * KBlock / 8; index += Threads) {
        const unsigned row = index / 8, column = (index % 8) * 8;
        qmm_frag::cp16(x + lie_spark_decode::activation_at<true>(row, column, KBlock),
                      input + (m0 + row) * K + k0 + column);
    }
    for (unsigned index = threadIdx.x; index < TileColumns * 4; index += Threads) {
        const unsigned row = index / 4, chunk = index % 4;
        const auto *from = codes + ((k0 / 32 + chunk / 2) * N + n0 + row) * 32 + (chunk % 2) * 16;
        auto *to = q + (chunk * TileColumns + row) * 16;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                     "r"(qmm_frag::smem(to)), "l"(from));
    }
    if (threadIdx.x < TileColumns) {
        const unsigned row = threadIdx.x, shift = (row & 1u) * 16u;
        const auto *pair = reinterpret_cast<const uint32_t *>(scales + (k0 / 32) * N + n0 + (row & ~1u));
        const uint32_t low = pair[0] >> shift;
        const uint32_t high = pair[N / 2] >> shift;
        d[row] = (low & 0xffffu) | (high << 16);
    }
    qmm_frag::commit();
}

template<unsigned N, unsigned K, bool Guarded>
__global__ void __launch_bounds__(Threads) q8_qsa_vector_pair_prefill(
    const __nv_bfloat16 *__restrict__ input, const unsigned char *__restrict__ codes,
    const uint16_t *__restrict__ scales, uint32_t *__restrict__ output,
    const uint32_t *__restrict__ fault) {
    static_assert(N % TileColumns == 0 && K % KBlock == 0);
    if constexpr (Guarded) {
        if (*fault) return;
    }
    extern __shared__ __align__(128) unsigned char storage[];
    const unsigned flat = blockIdx.y * (N / TileColumns) + blockIdx.x;
    const unsigned m0 = (flat % (M / TileRows)) * TileRows;
    const unsigned n0 = (flat / (M / TileRows)) * TileColumns;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr unsigned OutputsPerWarp = TileColumns / Warps;
    Tile accumulators[TileRows / 16];
    for (auto &tile : accumulators) tile.clear();
    stage<N, K>(input, codes, scales, storage, m0, n0, 0);
    for (unsigned block = 0; block < K / KBlock; ++block) {
        const unsigned slot = block & 1u;
        const auto *buffer = storage + slot * StageBytes;
        qmm_frag::wait<0>();
        __syncthreads();
        if (block + 1 < K / KBlock)
            stage<N, K>(input, codes, scales, storage + (slot ^ 1u) * StageBytes, m0, n0, (block + 1) * KBlock);
        const auto *x = reinterpret_cast<const __nv_bfloat16 *>(buffer);
        const auto *q = reinterpret_cast<const signed char *>(buffer + ActivationBytes);
        const auto *d = reinterpret_cast<const __half *>(q + CodeBytes);
        #pragma unroll
        for (unsigned k = 0; k < KBlock; k += 16) {
            lie_spark_decode::source_fragment<1, OutputsPerWarp / 8> fragment{};
            #pragma unroll
            for (unsigned j = 0; j < OutputsPerWarp / 8; ++j) {
                const unsigned column = warp * OutputsPerWarp + j * 8 + lane / 4;
                const float scale = __half2float(d[column * 2 + k / 32]);
                #pragma unroll
                for (unsigned h = 0; h < 2; ++h) {
                    const unsigned offset = (k / 16 * TileColumns + column) * 16 + (lane % 4) * 2 + h * 8;
                    fragment.b[j][0][h] = lie_iq2_pair_rne::pack(q[offset] * scale, q[offset + 1] * scale);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < TileRows / 16; ++i) {
                uint32_t activation[4];
                Tile::load_activation_swizzled(activation, x + i * 16 * KBlock, k, KBlock);
                accumulators[i].multiply_fragment(activation, fragment);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned i = 0; i < TileRows / 16; ++i) {
        #pragma unroll
        for (unsigned j = 0; j < OutputsPerWarp / 8; ++j) {
            const unsigned column = n0 + warp * OutputsPerWarp + j * 8 + (lane % 4) * 2;
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned row = m0 + i * 16 + lane / 4 + h * 8;
                output[(static_cast<size_t>(row) * N + column) / 2] =
                    lie_iq2_pair_rne::pack(accumulators[i].acc[j][2 * h], accumulators[i].acc[j][2 * h + 1]);
            }
        }
    }
}
template<unsigned N, unsigned K, bool Guarded>
lie_status launch_prefill(const lie_cuda_q8_0_mm_args *args,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span fault, lie_error *error) {
    static thread_local int configured_device = -1;
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status == cudaSuccess && configured_device != device) {
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, device);
        if (status == cudaSuccess &&
            (properties.major != 12 || properties.minor != 1 || properties.multiProcessorCount != 48))
            return LIE_UNSUPPORTED;
        if (status == cudaSuccess)
            status = cudaFuncSetAttribute(q8_qsa_vector_pair_prefill<N, K, Guarded>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * StageBytes);
        if (status == cudaSuccess) configured_device = device;
    }
    if (status == cudaSuccess) {
        q8_qsa_vector_pair_prefill<N, K, Guarded><<<dim3(N / TileColumns, M / TileRows),
            Threads, 2 * StageBytes, static_cast<cudaStream_t>(args->stream)>>>(
            static_cast<const __nv_bfloat16 *>(args->x.data),
            static_cast<const unsigned char *>(codes.data),
            static_cast<const uint16_t *>(scales.data), static_cast<uint32_t *>(args->output.data),
            static_cast<const uint32_t *>(fault.data));
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) return LIE_OK;
    if (error) snprintf(error->message, sizeof(error->message), "Q8 packed prefill: %s", cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_spark_q8_qsa_prefill_enqueue(const lie_cuda_q8_0_mm_args *args,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *error) {
    const auto validated = lie_spark_q8_qsa_prefill_validate(args, codes, scales, guard, error);
    if (validated != LIE_OK) return validated;
    return guard.data ?
        launch_prefill<LIE_SPARK_QSA_OUT_N, LIE_SPARK_QSA_OUT_K, true>(args, codes, scales, guard, error) :
        launch_prefill<LIE_SPARK_QSA_N, LIE_SPARK_QSA_K, false>(args, codes, scales, guard, error);
}

#if LIE_SPARK_Q8_SHARED_DOWN_PREFILL
extern "C" lie_status lie_spark_q8_shared_down_prefill_enqueue(const lie_cuda_q8_0_mm_args *args,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *error) {
    const auto validated = lie_spark_q8_shared_down_prefill_validate(args, codes, scales, guard, error);
    if (validated != LIE_OK) return validated;
    return launch_prefill<LIE_SPARK_SHARED_DOWN_N, LIE_SPARK_SHARED_DOWN_K, true>(args, codes, scales, guard, error);
}
#endif
