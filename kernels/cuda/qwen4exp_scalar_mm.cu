// SPDX-License-Identifier: MIT AND Apache-2.0
// Direct F16/F32 auxiliary projection over original GGUF weight bytes.
// Wide tile, three-stage prefetch and ordered split-K reduction adapted from
// feature/dgx-spark::qwen_bf16_mm.cu (89eb38d9), originally TensorFold v0.6.1
// qwen4_exp/cuda/bf16.py. Copyright (c) 2026 TensorFold contributors;
// see third_party/tensorfold-v061-path/LICENSE. Source encodings stay intact.
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include "spark_decode_tile.cuh"
#include "spark_cluster.cuh"
#include "spark_prefill.cuh"
#include "ds4_spark_decode.cuh"
#include "ds4_spark_native_decode.cuh"
#include "ds4_spark_native_prefill.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace {
namespace wmma = nvcuda::wmma;
constexpr int BK = 64, BN = 64, WARPS = 4, THREADS = WARPS * 32;

// The wide F32 source tile and its third BF16 component need more shared
// memory than BF16/F16. Two slots retain asynchronous prefetch within GB10's
// per-CTA budget; three slots would force every BM128 launch to synchronous
// fallback. Short F32 tiles and F16 keep the original three-slot schedule.
template<class Weight, int BM>
constexpr int native_stages = std::is_same_v<Weight, float> && BM == 128 ? 2 : 3;

template<class Weight>
__device__ __forceinline__ float weight_float(Weight value) {
    if constexpr (std::is_same_v<Weight, float>) return value;
    else return __half2float(value);
}

template<class Weight, bool OUTPUT_F32>
__global__ void scalar_mm(const __nv_bfloat16 *__restrict__ x,
                          const Weight *__restrict__ weights,
                          void *__restrict__ output,
                          uint32_t m, uint32_t n, uint32_t k, uint32_t stride) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t n0 = blockIdx.x * 4u + warp;
    const uint32_t m0 = blockIdx.y * 4u;
    const bool valid_n = n0 < n;
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    if (valid_n) {
        const Weight *row = weights + (uint64_t)n0 * k;
        for (uint32_t col = lane; col < k; col += 32u) {
            float w;
            if constexpr (std::is_same_v<Weight, float>) w = row[col];
            else w = __half2float(row[col]);
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t mr = m0 + t;
                if (mr < m) {
                    const float xv = __bfloat162float(x[(uint64_t)mr * stride + col]);
                    accum[t] = fmaf(xv, w, accum[t]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t)
        for (int offset = 16; offset; offset >>= 1)
            accum[t] += __shfl_down_sync(0xffffffffu, accum[t], offset);
    if (lane == 0 && valid_n) {
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t mr = m0 + t;
            if (mr < m) {
                const size_t at = (size_t)mr * n + n0;
                if constexpr (OUTPUT_F32) static_cast<float *>(output)[at] = accum[t];
                else static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(accum[t]);
            }
        }
    }
}

#ifdef LIE_SPARK_HC_INJECT_INPUT_REUSE
// HC injection: transpose warp ownership, not the dot-product traversal.
// Each warp owns one input row and reuses each BF16 load for all four F16
// output rows. The legacy scalar route assigns a warp to one output column
// and reuses each weight for four input rows. Both retain lane,+32 K order,
// four F32 accumulators and the same shuffle tree. This trades issued input
// loads for weight loads; cache/throughput benefit needs device measurement.
__global__ void narrow_four_f16_input_reuse(
    const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ weights, float *__restrict__ output,
    uint32_t m, uint32_t stride) {
    const unsigned lane=threadIdx.x&31u, row=blockIdx.x*4u+(threadIdx.x>>5u);
    if(row>=m)return; // Uniform across a full warp.
    float sum[4]={0.f,0.f,0.f,0.f};
    for(unsigned col=lane;col<10240u;col+=32u) {
        const float v=__bfloat162float(x[(uint64_t)row*stride+col]);
#pragma unroll
        for(unsigned n=0;n<4u;++n)
            sum[n]=fmaf(v,__half2float(weights[n*10240u+col]),sum[n]);
    }
#pragma unroll
    for(unsigned n=0;n<4u;++n)
        for(int offset=16;offset;offset>>=1)
            sum[n]+=__shfl_down_sync(0xffffffffu,sum[n],offset);
    if(lane==0u) {
#pragma unroll
        for(unsigned n=0;n<4u;++n)output[(size_t)row*4u+n]=sum[n];
    }
}
#endif

// The one-output decode projection otherwise leaves three of four warps idle.
// Keep the original F16/F32 bytes and source-FMA dot product, partitioning K
// across four warps before the final ordered four-part reduction. This path
// does not change the wide Tensor Core or prefill policies.
template<class Weight, bool OUTPUT_F32, bool PER_ROW=false>
__global__ void narrow_one_mm(const __nv_bfloat16 *__restrict__ x,
                              const Weight *__restrict__ weights,
                              void *__restrict__ output,
                              uint32_t m,uint32_t k,uint32_t stride) {
    // A block per shared gate keeps the singleton K partition and merge
    // order even when the owner submits several rows in one graph node.
    if constexpr(PER_ROW) {
        static_assert(OUTPUT_F32);
        x+=(uint64_t)blockIdx.x*stride;
        output=static_cast<float *>(output)+blockIdx.x;
    }
    const unsigned lane=threadIdx.x&31u,warp=threadIdx.x>>5u;
    float accum[4]={0.f,0.f,0.f,0.f};
    for(uint32_t col=threadIdx.x;col<k;col+=128u) {
        const float weight=weight_float(weights[col]);
#pragma unroll
        for(unsigned row=0;row<4u;++row)
            if(row<m)accum[row]=fmaf(
                __bfloat162float(x[(uint64_t)row*stride+col]),weight,accum[row]);
    }
    __shared__ float partial[4][4];
#pragma unroll
    for(unsigned row=0;row<4u;++row) {
        float value=accum[row];
        for(unsigned offset=16u;offset;offset>>=1u)
            value+=__shfl_down_sync(0xffffffffu,value,offset);
        if(lane==0u)partial[warp][row]=value;
    }
    __syncthreads();
    if(warp==0u)for(unsigned row=0;row<m;++row) {
        float value=lane<4u?partial[lane][row]:0.f;
        value+=__shfl_down_sync(0xffffffffu,value,2);
        value+=__shfl_down_sync(0xffffffffu,value,1);
        if(lane==0u) {
            if constexpr(OUTPUT_F32)static_cast<float *>(output)[row]=value;
            else static_cast<__nv_bfloat16 *>(output)[row]=__float2bfloat16_rn(value);
        }
    }
}


/* Adapt DS4's per-output CTA scheduling for the N4/K10240 F16 decode
 * projection. Each lane retains the original scalar K traversal and warp
 * reduction, preserving the model's F32 output bits. Prefill is separate. */
template<bool COHORT>
__global__ void narrow_four_f16_rowcta(const __nv_bfloat16 *__restrict__ x,
    const __half *__restrict__ weights,float *__restrict__ output,uint32_t stride) {
    const unsigned column=blockIdx.x,lane=threadIdx.x;
    const unsigned row=COHORT?blockIdx.y:0u;
    const __half *weight=weights+(uint64_t)column*10240u;
    const __nv_bfloat16 *input=x+(uint64_t)row*stride;
    float value=0.f;
    for(unsigned k=lane;k<10240u;k+=32u)
        value=__fmaf_rn(__bfloat162float(input[k]),
                        __half2float(weight[k]),value);
#pragma unroll
    for(unsigned delta=16u;delta;delta>>=1u)
        value+=__shfl_down_sync(0xffffffffu,value,delta);
    if(!lane)output[row*4u+column]=value;
}

__device__ __forceinline__ void async_copy_16(
    void *destination, const void *source, int bytes) {
    const unsigned address = (unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
        "r"(address), "l"(source), "r"(bytes) : "memory");
}

template<class Weight, int BM,bool REGISTER=true>
__device__ __forceinline__ void queue_tile(
    const __nv_bfloat16 *x, const Weight *weights,
    __nv_bfloat16 *sx, Weight *sw, uint32_t m, uint32_t n,
    uint32_t k, uint32_t stride, uint32_t k0, int stage) {
    const int tid = threadIdx.x;
    const uint2 origin=lie_spark_decode::dense_origin<BM,BN>(m,n,k);
    __nv_bfloat16 *xt = sx + (size_t)stage * BM * BK;
    Weight *wt = sw + (size_t)stage * BN * BK;
    for (int at = tid; at < BM * BK / 8; at += THREADS) {
        const uint32_t row = origin.x + (uint32_t)(at / (BK / 8));
        const uint32_t col = k0 + (uint32_t)(at % (BK / 8)) * 8u;
        const __nv_bfloat16 *source = row < m ? x + (size_t)row * stride + col : x;
        async_copy_16(xt+lie_spark_decode::activation_at<REGISTER>(at/(BK/8),(at%(BK/8))*8),
            source,row<m?16:0);
    }
    constexpr int VECTOR = 16 / sizeof(Weight);
    for (int at = tid; at < BN * BK / VECTOR; at += THREADS) {
        const uint32_t row = origin.y + (uint32_t)(at / (BK / VECTOR));
        const uint32_t col = k0 + (uint32_t)(at % (BK / VECTOR)) * VECTOR;
        const Weight *source = row < n ? weights + (size_t)row * k + col : weights;
        async_copy_16(wt + (size_t)at * VECTOR, source, row < n ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_tile(int queued) {
    if (queued >= 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (queued == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<bool SPLIT, bool F32>
__device__ __forceinline__ void store_result(
    float value, size_t index, size_t elements, void *output, float *partials) {
    if constexpr (SPLIT) partials[(size_t)blockIdx.z * elements + index] = value;
    else if constexpr (F32) static_cast<float *>(output)[index] = value;
    else static_cast<__nv_bfloat16 *>(output)[index] = __float2bfloat16_rn(value);
}

template<class Weight, int BM, bool SPLIT, bool F32, bool PIPELINED,bool REGISTER=true,bool CLUSTER=false>
__global__ void native_tensorcore(
    const __nv_bfloat16 *__restrict__ x, const Weight *__restrict__ weights,
    void *__restrict__ output, float *__restrict__ partials,
    uint32_t m, uint32_t n, uint32_t k, uint32_t stride, uint32_t split_k) {
    constexpr int STAGES = native_stages<Weight, BM>;
    constexpr int PLANES = std::is_same_v<Weight, float> ? 3 : 2;
    constexpr int DEPTH = PIPELINED ? STAGES : 1;
    constexpr int N_TILES = BN / 16, TILES_PER_WARP = (BM / 16) * N_TILES / WARPS;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const uint2 origin=lie_spark_decode::dense_origin<BM,BN>(m,n,k);
    const uint32_t m0=origin.x,n0=origin.y;
    const uint32_t blocks_per_slice = k / (split_k * BK);
    const uint32_t first_k = blockIdx.z * blocks_per_slice * BK;
    const size_t elements = (size_t)m * n;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx = reinterpret_cast<__nv_bfloat16 *>(shared_bytes);
    Weight *sw = reinterpret_cast<Weight *>(sx + DEPTH * BM * BK);
    __nv_bfloat16 *whi = REGISTER ? nullptr : reinterpret_cast<__nv_bfloat16 *>(sw + DEPTH * BN * BK);
    __nv_bfloat16 *wlo = REGISTER ? nullptr : whi + BN * BK;
    __nv_bfloat16 *wlo2 = !REGISTER && PLANES == 3 ? wlo + BN * BK : nullptr;
    __shared__ __align__(32) float staged[WARPS * 16 * 16];
    __shared__ unsigned scalar_fallback;
    if (!tid) scalar_fallback = 0u;
    __syncthreads();
    lie_spark_decode::tile16<REGISTER> acc[TILES_PER_WARP];
    for (int t = 0; t < TILES_PER_WARP; ++t) acc[t].clear();
    int next = 0, queued = 0;
    if constexpr (PIPELINED) {
        while (next < (int)blocks_per_slice && queued < STAGES) {
            queue_tile<Weight, BM,REGISTER>(x, weights, sx, sw, m, n, k, stride,
                first_k + (uint32_t)next * BK, next % STAGES);
            ++next; ++queued;
        }
    }
    for (uint32_t block = 0; block < blocks_per_slice; ++block) {
        const __nv_bfloat16 *xt;
        const Weight *wt;
        if constexpr (PIPELINED) {
            wait_tile(queued);
            __syncthreads();
            xt = sx + (size_t)(block % STAGES) * BM * BK;
            wt = sw + (size_t)(block % STAGES) * BN * BK;
        } else {
            const uint32_t k0 = first_k + block * BK;
            for (int at = tid; at < BM * BK; at += THREADS) {
                const uint32_t row = m0 + (uint32_t)(at / BK);
                sx[lie_spark_decode::activation_at<REGISTER>(at/BK,at%BK)] =
                    row < m ? x[(size_t)row * stride + k0 + (uint32_t)(at % BK)] :
                                   __float2bfloat16_rn(0.f);
            }
            for (int at = tid; at < BN * BK; at += THREADS) {
                const uint32_t row = n0 + (uint32_t)(at / BK);
                if (row < n) sw[at] = weights[(size_t)row * k + k0 + (uint32_t)(at % BK)];
                else if constexpr (std::is_same_v<Weight, float>) sw[at] = 0.f;
                else sw[at] = __float2half_rn(0.f);
            }
            __syncthreads();
            xt = sx; wt = sw;
        }
        if constexpr(!REGISTER)for (int at = tid; at < BN * BK; at += THREADS) {
            const float value = weight_float(wt[at]);
            __nv_bfloat16 hi = __float2bfloat16_rn(value);
            const uint32_t bits = __float_as_uint(value);
            const bool finite = (bits & 0x7f800000u) != 0x7f800000u;
            /* Finite F32 near FLT_MAX may round to BF16 infinity. Clamp the
             * high component, retaining the remainder in the lower planes. */
            if (finite && (__bfloat16_as_ushort(hi) & 0x7fffu) == 0x7f80u)
                hi = __ushort_as_bfloat16((unsigned short)((bits >> 16u & 0x8000u) | 0x7f7fu));
            const float r1 = value - __bfloat162float(hi);
            const __nv_bfloat16 lo = __float2bfloat16_rn(r1);
            float residual = r1 - __bfloat162float(lo);
            whi[at] = hi; wlo[at] = lo;
            if constexpr (PLANES == 3) {
                const __nv_bfloat16 lo2 = __float2bfloat16_rn(residual);
                wlo2[at] = lo2;
                residual -= __bfloat162float(lo2);
            }
            /* BF16 cannot represent the smallest F32 subnormals. A tile with
             * such a value, or nonfinite data, recomputes from source below. */
            if (!finite || residual != 0.f) atomicOr(&scalar_fallback, 1u);
        }
        __syncthreads();
        for(int kb=0;kb<BK;kb+=16) {
            if constexpr(REGISTER) {
                auto source=[&](int nr,int kc) {return weight_float(wt[(warp*16+nr)*BK+kc]);};
                const auto fragment=lie_spark_decode::tile16<true>::decode_source<PLANES,true>(source,kb,&scalar_fallback);
                #pragma unroll
                for(int t=0;t<TILES_PER_WARP;++t) {
                    uint32_t a[4];lie_spark_decode::tile16<true>::load_activation_swizzled(a,xt+t*16*BK,kb);
                    acc[t].multiply_fragment(a,fragment);
                }
            } else {
                for(int t=0;t<TILES_PER_WARP;++t) {
                    const int tile=warp+WARPS*t,mi=tile/N_TILES,ni=tile%N_TILES;
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0, b1;
                    wmma::load_matrix_sync(a, xt + mi * 16 * BK + kb, BK);
                    wmma::load_matrix_sync(b0, whi + ni * 16 * BK + kb, BK);
                    wmma::load_matrix_sync(b1, wlo + ni * 16 * BK + kb, BK);
                    wmma::mma_sync(acc[t].acc, a, b0, acc[t].acc);
                    wmma::mma_sync(acc[t].acc, a, b1, acc[t].acc);
                    if constexpr (PLANES == 3) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b2;
                        wmma::load_matrix_sync(b2, wlo2 + ni * 16 * BK + kb, BK);
                        wmma::mma_sync(acc[t].acc, a, b2, acc[t].acc);
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (PIPELINED) {
            --queued;
            if (next < (int)blocks_per_slice) {
                queue_tile<Weight, BM,REGISTER>(x, weights, sx, sw, m, n, k, stride,
                    first_k + (uint32_t)next * BK, next % STAGES);
                ++next; ++queued;
            }
        }
    }
    if (scalar_fallback) {
        for (int at = warp; at < BM * BN; at += WARPS) {
            const uint32_t row = m0 + (uint32_t)(at / BN), col = n0 + (uint32_t)(at % BN);
            float value = 0.f;
            if (row < m && col < n) {
                for (uint32_t i = first_k + (uint32_t)lane;
                     i < first_k + blocks_per_slice * BK; i += 32u)
                    value = fmaf(__bfloat162float(x[(size_t)row * stride + i]),
                        weight_float(weights[(size_t)col * k + i]), value);
            }
            for (int offset = 16; offset; offset >>= 1)
                value += __shfl_down_sync(0xffffffffu, value, offset);
            if(!lane&&row<m&&col<n) {
                if constexpr(CLUSTER)reinterpret_cast<float*>(shared_bytes)[at]=value;
                else store_result<SPLIT,F32>(value,(size_t)row*n+col,elements,output,partials);
            }
        }
        if constexpr(!CLUSTER)return;
    }
    if constexpr(CLUSTER) {
        static_assert(BM==16&&SPLIT&&REGISTER,"Cluster decode tile");
        // All asynchronous source reads are drained before their shared slots
        // become partials. An exceptional slice cannot leave before its peers.
        qmm_frag::wait<0>();__syncthreads();
        float *mine=reinterpret_cast<float*>(shared_bytes);
        if(!scalar_fallback)acc[0].store(mine+warp*16,BN);
        lie_spark_cluster::finish_ordered<BM,BN,F32>(mine,output,m,n,m0,n0,split_k);
        return;
    }
    for (int t = 0; t < TILES_PER_WARP; ++t) {
        const int tile = warp + WARPS * t, mi = tile / N_TILES, ni = tile % N_TILES;
        float *slot = staged + warp * 16 * 16;
        acc[t].store(slot);
        __syncwarp();
        for (int at = lane; at < 16 * 16; at += 32) {
            const uint32_t row = m0 + (uint32_t)(mi * 16 + at / 16);
            const uint32_t col = n0 + (uint32_t)(ni * 16 + at % 16);
            if (row < m && col < n)
                store_result<SPLIT, F32>(slot[at], (size_t)row * n + col, elements, output, partials);
        }
        __syncwarp();
    }
}

template<bool F32>
__global__ void reduce_partials(const float *__restrict__ partials,
    void *__restrict__ output, size_t elements, uint32_t split_k) {
    for (uint32_t lane = threadIdx.x; lane < 1024u; lane += THREADS) {
        const size_t at = (size_t)blockIdx.x * 1024u + lane;
        if (at >= elements) continue;
        float value = partials[at];
        for (uint32_t slice = 1u; slice < split_k; ++slice)
            value += partials[(size_t)slice * elements + at];
        if constexpr (F32) static_cast<float *>(output)[at] = value;
        else static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(value);
    }
}

static lie_status cuda_result(cudaError_t result, lie_error *e) {
    if (result == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                         "Qwen4Exp scalar matmul enqueue failed: %s", cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}

template<class Weight, int BM, bool SPLIT, bool F32, bool PIPELINED>
static lie_status launch_tensorcore(const lie_cuda_qwen4exp_scalar_mm_args *a,
    const lie_cuda_qwen4exp_scalar_mm_sizes *sizes, lie_error *e,
    bool allow_cluster,bool *clustered) {
    constexpr int STAGES = native_stages<Weight, BM>;
    constexpr int depth = PIPELINED ? STAGES : 1;
    constexpr size_t shared = (size_t)depth * BM * BK * sizeof(__nv_bfloat16) +
        (size_t)depth * BN * BK * sizeof(Weight);
    if constexpr(BM==16&&SPLIT)if(allow_cluster&&sizes->split_k<=8u) {
        auto kernel=native_tensorcore<Weight,BM,SPLIT,F32,PIPELINED,true,true>;
        const dim3 grid(sizes->grid_n,(a->m+BM-1u)/BM,sizes->split_k);
        cudaLaunchConfig_t config;cudaLaunchAttribute attribute;bool eligible=false;
        cudaError_t status=lie_spark_cluster::prepare(kernel,grid,dim3(THREADS),shared,
            static_cast<cudaStream_t>(a->stream),sizes->split_k,config,attribute,eligible);
        if(status!=cudaSuccess)return cuda_result(status,e);
        if(eligible) {
            status=cudaLaunchKernelEx(&config,kernel,
                static_cast<const __nv_bfloat16*>(a->x.data),static_cast<const Weight*>(a->weights.data),
                a->output.data,static_cast<float*>(nullptr),a->m,a->n,a->k,a->input_stride,sizes->split_k);
            *clustered=status==cudaSuccess;
            return cuda_result(status,e);
        }
    }
    if constexpr (shared + WARPS * 16 * 16 * sizeof(float) + 16u > 48u * 1024u) {
        static thread_local bool configured = false;
        if (!configured) {
            cudaError_t status = cudaFuncSetAttribute(
                native_tensorcore<Weight, BM, SPLIT, F32, PIPELINED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                if constexpr (PIPELINED)
                    return launch_tensorcore<Weight, BM, SPLIT, F32, false>(a, sizes, e,allow_cluster,clustered);
                else if constexpr (BM > 16)
                    return launch_tensorcore<Weight, 16, SPLIT, F32, false>(a, sizes, e,allow_cluster,clustered);
                else return cuda_result(status, e);
            }
            configured = true;
        }
    }
    const dim3 grid(sizes->grid_n, (a->m + BM - 1u) / BM, sizes->split_k);
    native_tensorcore<Weight, BM, SPLIT, F32, PIPELINED><<<grid, THREADS, shared,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16 *>(a->x.data), static_cast<const Weight *>(a->weights.data),
        a->output.data, static_cast<float *>(a->partials.data),
        a->m, a->n, a->k, a->input_stride, sizes->split_k);
    return cuda_result(cudaGetLastError(), e);
}

template<class Weight, int BM>
static lie_status dispatch_tensorcore(const lie_cuda_qwen4exp_scalar_mm_args *a,
    const lie_cuda_qwen4exp_scalar_mm_sizes *sizes, lie_error *e,
    bool allow_cluster,bool *clustered) {
    const bool pipeline = a->input_stride % 8u == 0u &&
        (uintptr_t)a->x.data % 16u == 0u && (uintptr_t)a->weights.data % 16u == 0u;
    if (sizes->split_k > 1u) {
        if(a->output_f32)
            return pipeline ? launch_tensorcore<Weight, BM, true, true, true>(a, sizes, e,allow_cluster,clustered) :
                              launch_tensorcore<Weight, BM, true, true, false>(a, sizes, e,allow_cluster,clustered);
        return pipeline ? launch_tensorcore<Weight, BM, true, false, true>(a, sizes, e,allow_cluster,clustered) :
                          launch_tensorcore<Weight, BM, true, false, false>(a, sizes, e,allow_cluster,clustered);
    }
    if (a->output_f32)
        return pipeline ? launch_tensorcore<Weight, BM, false, true, true>(a, sizes, e,allow_cluster,clustered) :
                          launch_tensorcore<Weight, BM, false, true, false>(a, sizes, e,allow_cluster,clustered);
    return pipeline ? launch_tensorcore<Weight, BM, false, false, true>(a, sizes, e,allow_cluster,clustered) :
                      launch_tensorcore<Weight, BM, false, false, false>(a, sizes, e,allow_cluster,clustered);
}
}

template<class Weight,bool F32>
static lie_status wide_prefill(const lie_cuda_qwen4exp_scalar_mm_args *a,
    const lie_cuda_qwen4exp_scalar_mm_sizes &sizes,lie_error *e,unsigned tile=0) {
    const bool pipeline=a->input_stride%8u==0u&&(uintptr_t)a->x.data%16u==0u&&
        (uintptr_t)a->weights.data%16u==0u;
    cudaError_t code=lie_spark_prefill::dispatch<lie_spark_prefill::native_source<Weight>,F32,false>(
        tile,a->x.data,a->weights.data,a->output.data,
        sizes.split_k>1u?static_cast<float*>(a->partials.data):nullptr,
        a->m,a->n,a->k,a->input_stride,sizes.split_k,nullptr,
        static_cast<cudaStream_t>(a->stream),pipeline);
    if(code!=cudaSuccess)return cuda_result(code,e);
    if(sizes.split_k>1u) {
        const size_t elements=(size_t)a->m*a->n;
        reduce_partials<F32><<<dim3((unsigned)((elements+1023u)/1024u)),THREADS,0,
            static_cast<cudaStream_t>(a->stream)>>>(static_cast<const float*>(a->partials.data),
            a->output.data,elements,sizes.split_k);
        code=cudaGetLastError();
    }
    return cuda_result(code,e);
}

static lie_status wide_prefill_dispatch(const lie_cuda_qwen4exp_scalar_mm_args *a,
    const lie_cuda_qwen4exp_scalar_mm_sizes &sizes,lie_error *e,unsigned tile=0) {
    if(a->weight_type==LIE_GGUF_F32)return a->output_f32?wide_prefill<float,true>(a,sizes,e,tile):
        wide_prefill<float,false>(a,sizes,e,tile);
    return a->output_f32?wide_prefill<__half,true>(a,sizes,e,tile):
        wide_prefill<__half,false>(a,sizes,e,tile);
}

static lie_status enqueue_impl(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e,bool allow_cluster,
    bool allow_prefill=true,bool allow_narrow=true,bool padded_n4=false) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_scalar_mm_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    if(lie_spark_prefill_eligible(a->m,a->n,a->k)) {
        if(allow_prefill)return wide_prefill_dispatch(a,sizes,e);
        sizes.block_n=64u;sizes.grid_n=(a->n+63u)/64u;
    }
    if(padded_n4&&a->n==4u&&a->k%64u==0u&&a->k>=1024u) {
        sizes.block_n=BN;sizes.grid_n=1u;
        sizes.block_m=a->m>128u?128u:16u;
        sizes.grid_m=(a->m+sizes.block_m-1u)/sizes.block_m;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    if(allow_narrow&&a->n==1u&&a->m==1u&&a->k>=1024u) {
        if(a->weight_type==LIE_GGUF_F32) {
            if(a->output_f32)narrow_one_mm<float,true><<<1,128,0,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data),a->output.data,
                a->m,a->k,a->input_stride);
            else narrow_one_mm<float,false><<<1,128,0,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data),a->output.data,
                a->m,a->k,a->input_stride);
        } else {
            if(a->output_f32)narrow_one_mm<__half,true><<<1,128,0,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data),a->output.data,
                a->m,a->k,a->input_stride);
            else narrow_one_mm<__half,false><<<1,128,0,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data),a->output.data,
                a->m,a->k,a->input_stride);
        }
        return cuda_result(cudaGetLastError(),e);
    }
    if (sizes.block_n == BN) {
        bool clustered=false;
        if (a->weight_type == LIE_GGUF_F32)
            st = sizes.block_m == 128u ? dispatch_tensorcore<float, 128>(a, &sizes, e,allow_cluster,&clustered) :
                                        dispatch_tensorcore<float, 16>(a, &sizes, e,allow_cluster,&clustered);
        else
            st = sizes.block_m == 128u ? dispatch_tensorcore<__half, 128>(a, &sizes, e,allow_cluster,&clustered) :
                                        dispatch_tensorcore<__half, 16>(a, &sizes, e,allow_cluster,&clustered);
        if (st != LIE_OK || sizes.split_k == 1u || clustered) return st;
        const size_t elements = (size_t)a->m * a->n;
        const uint32_t blocks = (uint32_t)((elements + 1023u) / 1024u);
        if (a->output_f32)
            reduce_partials<true><<<blocks, THREADS, 0, stream>>>(
                static_cast<const float *>(a->partials.data), a->output.data, elements, sizes.split_k);
        else
            reduce_partials<false><<<blocks, THREADS, 0, stream>>>(
                static_cast<const float *>(a->partials.data), a->output.data, elements, sizes.split_k);
        return cuda_result(cudaGetLastError(), e);
    }
    const dim3 grid(sizes.grid_n, sizes.grid_m);
    if (a->weight_type == LIE_GGUF_F32) {
        if (a->output_f32)
            scalar_mm<float, true><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
        else
            scalar_mm<float, false><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
    } else {
        if (a->output_f32)
            scalar_mm<__half, true><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
        else
            scalar_mm<__half, false><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
    }
    return cuda_result(cudaGetLastError(), e);
}

template<unsigned TYPE,unsigned ROWS,bool F32>
static lie_status ds4_native_launch(const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    const auto stream=static_cast<cudaStream_t>(a->stream);
    const uint64_t stride=(uint64_t)a->k*(TYPE==0?4u:2u);
    const bool split=TYPE==1&&a->n<=1024u&&a->k>=4096u&&a->k%1024u==0u&&
        !(((uintptr_t)a->x.data|(uintptr_t)a->weights.data)&7u)&&a->input_stride%4u==0u;
    if(split)lie_ds4_spark::native_f16_split<ROWS,F32><<<a->n,256,0,stream>>>(
        a->output.data,(const char *)a->weights.data,(const __nv_bfloat16 *)a->x.data,
        a->m,a->k,a->n,stride,a->input_stride);
    else lie_ds4_spark::native_matvec_rows<TYPE,ROWS,F32><<<(a->n+3u)/4u,128,0,stream>>>(
        a->output.data,(const char *)a->weights.data,(const __nv_bfloat16 *)a->x.data,
        a->m,a->k,a->n,stride,a->input_stride);
    return cuda_result(cudaGetLastError(),e);
}
template<unsigned TYPE,bool F32>
static lie_status ds4_native_rows(const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    if(a->m==1u)return ds4_native_launch<TYPE,1,F32>(a,e);
    if(a->m==2u)return ds4_native_launch<TYPE,2,F32>(a,e);
    if(a->m<=4u)return ds4_native_launch<TYPE,4,F32>(a,e);
    return ds4_native_launch<TYPE,8,F32>(a,e);
}
extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    if(a->m>8u)return LIE_UNSUPPORTED;
    if(a->weight_type==LIE_GGUF_F32)return a->output_f32?
        ds4_native_rows<0,true>(a,e):ds4_native_rows<0,false>(a,e);
    return a->output_f32?ds4_native_rows<1,true>(a,e):ds4_native_rows<1,false>(a,e);
}

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return enqueue_impl(a,e,true);
}
#ifdef LIE_SPARK_HC_INJECT_INPUT_REUSE
extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_n4_input_reuse_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    if(!a||a->n!=4u||a->k!=10240u||a->weight_type!=LIE_GGUF_F16||
       !a->output_f32)return LIE_INVALID;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    narrow_four_f16_input_reuse<<<(a->m-1u)/4u+1u,128,0,
        static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const __half *>(a->weights.data),
            static_cast<float *>(a->output.data),a->m,a->input_stride);
    return cuda_result(cudaGetLastError(),e);
}
#endif

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_shared_gate_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    if(!a||a->m<2u||a->m>8u||a->n!=1u||a->k!=2560u||
       a->weight_type!=LIE_GGUF_F32||a->output_f32!=1u)return LIE_INVALID;
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    narrow_one_mm<float,true,true><<<a->m,128,0,static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16 *>(a->x.data),
        static_cast<const float *>(a->weights.data),a->output.data,
        1u,a->k,a->input_stride);
    return cuda_result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    if(!a||!a->m||a->m>8u||a->n!=4u||a->k!=10240u||
       a->weight_type!=LIE_GGUF_F16||!a->output_f32)return LIE_INVALID;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    auto stream=static_cast<cudaStream_t>(a->stream);
    auto input=static_cast<const __nv_bfloat16 *>(a->x.data);
    auto weights=static_cast<const __half *>(a->weights.data);
    auto output=static_cast<float *>(a->output.data);
    if(a->m==1u)
        narrow_four_f16_rowcta<false><<<4,32,0,stream>>>(input,weights,output,a->input_stride);
    else
        narrow_four_f16_rowcta<true><<<dim3(4,a->m),32,0,stream>>>(input,weights,output,a->input_stride);
    return cuda_result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    if(!a||a->m!=1u||a->n!=4u||a->k!=10240u||
       a->weight_type!=LIE_GGUF_F16||!a->output_f32)return LIE_INVALID;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    if (((uintptr_t)a->x.data | (uintptr_t)a->weights.data) & 7u)
        return lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(a,e);
    lie_ds4_spark::matvec_f16_split<1><<<4,256,0,(cudaStream_t)a->stream>>>(
        (float *)a->output.data,(const char *)a->weights.data,
        (const __nv_bfloat16 *)a->x.data,1u,10240u,4u,20480u);
    return cuda_result(cudaGetLastError(),e);
}

#ifdef LIE_CUDA_NUMERIC_TESTS
/* Upstream F32-activation instantiation for comparison against the BF16
 * boundary adapter, on exactly representable expanded BF16 inputs. */
extern "C" lie_status lie_test_ds4_n4_f32_input_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,const float *x,lie_error *e) {
    lie_ds4_spark::matvec_f16_split<1><<<4,256,0,(cudaStream_t)a->stream>>>(
        (float *)a->output.data,(const char *)a->weights.data,x,1u,10240u,4u,20480u);
    return cuda_result(cudaGetLastError(),e);
}
extern "C" lie_status lie_test_native_mm_n4_rowcta_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(a,e);
}

extern "C" lie_status lie_test_native_mm_n4_split8_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue(a,e);
}

extern "C" lie_status lie_test_native_mm_padded_n4_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    if(!a||a->n!=4u||a->k%64u||a->k<1024u)
        return LIE_INVALID;
    return enqueue_impl(a,e,true,true,true,true);
}
extern "C" lie_status lie_test_native_mm_legacy_narrow_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return enqueue_impl(a,e,true,true,false);
}
extern "C" lie_status lie_test_native_mm_legacy_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return enqueue_impl(a,e,true,false);
}
extern "C" lie_status lie_test_native_mm_prefill_tile_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,unsigned tile,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    if(!a||tile>=LIE_SPARK_PREFILL_SHAPES||a->k%64u)return LIE_INVALID;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    return st==LIE_OK?wide_prefill_dispatch(a,sizes,e,tile):st;
}
extern "C" lie_status lie_test_native_mm_buffered_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return enqueue_impl(a,e,false);
}
#endif

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_ds4_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    const dim3 grid((a->n+63u)/64u,1u,min(8u,(a->m+15u)/16u));
#define DS4_TC(TYPE,F32) lie_ds4_spark::matrix_tc<TYPE,F32><<<grid,128,0,(cudaStream_t)a->stream>>>( \
    a->output.data,(const __nv_bfloat16 *)a->x.data,(const char *)a->weights.data, \
    a->m,a->k,a->n,(uint64_t)a->k*(TYPE==0?4u:2u),a->input_stride)
    if(a->weight_type==LIE_GGUF_F32) {
        if(a->output_f32){DS4_TC(0,true);}else{DS4_TC(0,false);}
    } else {
        if(a->output_f32){DS4_TC(1,true);}else{DS4_TC(1,false);}
    }
#undef DS4_TC
    return cuda_result(cudaGetLastError(),e);
}
