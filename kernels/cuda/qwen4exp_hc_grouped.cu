// SPDX-License-Identifier: MIT AND Apache-2.0
// Qwen4Exp grouped MoE hyper-connection write-back, adapted from the
// TensorFold qwen4_exp/cuda/glue.py eleven-slot weighted write-back.
// Fused write/norm staging follows feature/dgx-spark 89eb38d9 hc_write_norm.cu.
// Retain third_party/tensorfold-v061-path/LICENSE and NOTICE.
#include "cuda_qwen4exp_hc_internal.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include "ds4_spark_hc_writeback.cuh"
#ifdef LIE_SPARK_HC_PARALLEL_PREFILL
#include "hc_parallel_streams.cuh"
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {
using B = __nv_bfloat16;
constexpr unsigned HIDDEN = 2560u, STREAMS = 4u, ROUTES = 11u;
constexpr unsigned TILES = 8u;

__device__ __forceinline__ B round_bf16(float value) {
    return __float2bfloat16_rn(value);
}
__device__ __forceinline__ float as_float(B value) {
    return __bfloat162float(value);
}

__device__ __forceinline__ float norm_weight(
    const lie_cuda_qwen4exp_tensor_view &v,uint64_t index) {
    if(v.type==LIE_GGUF_F32)return ((const float *)v.encoded.data)[index];
    if(v.type==LIE_GGUF_F16)return __half2float(((const __half *)v.encoded.data)[index]);
    if(v.type==LIE_GGUF_BF16)return as_float(((const B *)v.encoded.data)[index]);
    const uint8_t *block=(const uint8_t *)v.encoded.data+(index/32u)*34u;
    return __half2float(*reinterpret_cast<const __half *>(block))*
        (float)((const int8_t *)(block+2u))[index%32u];
}

template<bool NORMALIZE,bool EXPERT_F32>
__global__ void grouped_writeback(lie_cuda_qwen4exp_hc_grouped_args a,
    lie_cuda_qwen4exp_hc_readout_args r) {
    const unsigned row = blockIdx.x, thread = threadIdx.x;
    if (*(const unsigned *)a.fault.data) return;

    const B *expert_outputs = (const B *)a.expert_outputs.data;
    const float *weights = (const float *)a.route_weights.data;
    B branch[TILES][4];
    for (unsigned tile = 0; tile < TILES; ++tile) {
        const unsigned d = tile * 512u + thread * 4u;
        float routed[4] = {0.f, 0.f, 0.f, 0.f};
        if (d < HIDDEN) {
            for (unsigned route = 0; route < ROUTES; ++route) {
                const float weight = weights[(uint64_t)row * ROUTES + route];
                const uint64_t at=((uint64_t)row*ROUTES+route)*HIDDEN+d;
                float4 values;
                if constexpr(EXPERT_F32)
                    values=lie_bf16_vector::load_float4((const float *)a.expert_outputs.data+at);
                else {
                    const uint2 bits=lie_bf16_vector::load4(expert_outputs+at);
                    values=make_float4(lie_bf16_vector::component(bits,0),
                        lie_bf16_vector::component(bits,1),lie_bf16_vector::component(bits,2),
                        lie_bf16_vector::component(bits,3));
                }
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    routed[j] = __fmaf_rn(lie_bf16_vector::component(values,j), weight, routed[j]);
            }
            // Router already supplies the shared slot's weight. Both phases
            // follow the source's eleven ordered F32 FMAs and round once;
            // only the original down-output storage precision differs.
            #pragma unroll
            for(unsigned j=0;j<4;++j)branch[tile][j]=round_bf16(routed[j]);
        } else {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) branch[tile][j] = round_bf16(0.f);
        }
    }

    __shared__ float warp_sums[TILES * 4u];
    __shared__ float inverse;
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
                    result[j]=__hfma(branch[tile][j],injection,h[offset]);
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
        if constexpr(NORMALIZE) {
            if(!thread) {
                float total=0.f;
                for(unsigned chunk=0;chunk<chunks;++chunk)
                    total=__fadd_rn(total,__fadd_rn(warp_sums[chunk*2u],warp_sums[chunk*2u+1u]));
                inverse=lie_hc_reduction::inverse_rms(total,1.f/(float)HIDDEN,r.epsilon);
            }
            __syncthreads();
            for(unsigned tile=0;tile<TILES;++tile) {
                const unsigned first=tile*512u+thread*4u;
                #pragma unroll
                for(unsigned j=0;j<4u;++j) {
                    const unsigned d=first+j;
                    if(d<HIDDEN) {
                        const uint64_t column=(uint64_t)stream*HIDDEN+d;
                        ((B *)r.normed.data)[(uint64_t)row*STREAMS*HIDDEN+column]=
                            round_bf16(__fmul_rn(__fmul_rn(values[tile][j],inverse),
                                norm_weight(r.norm,column)));
                    }
                }
            }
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
    if(lie_ds4_hc_writeback::selected(a->rows,a->mode)) {
        if(a->expert_output_f32)
            lie_ds4_hc_writeback::combine<true,true><<<dim3(10,4,a->rows),64,0,(cudaStream_t)a->stream>>>(*a);
        else lie_ds4_hc_writeback::combine<true,false><<<dim3(10,4,a->rows),64,0,(cudaStream_t)a->stream>>>(*a);
        return backend_error(cudaGetLastError(),e);
    }
    if(a->expert_output_f32)
        grouped_writeback<false,true><<<a->rows,128,0,(cudaStream_t)a->stream>>>(
            *a,lie_cuda_qwen4exp_hc_readout_args{});
    else
        grouped_writeback<false,false><<<a->rows,128,0,(cudaStream_t)a->stream>>>(
            *a,lie_cuda_qwen4exp_hc_readout_args{});
    return backend_error(cudaGetLastError(), e);
}

extern "C" lie_status lie_cuda_qwen4exp_hc_grouped_norm_kernel(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
#ifdef LIE_SPARK_HC_PARALLEL_PREFILL
    if(a->mode==LIE_CUDA_QMM_PREFILL&&a->rows==2048u&&!a->expert_output_f32) {
        lie_hc_parallel_streams::write_norm<true>
            <<<a->rows,lie_hc_parallel_streams::THREADS,0,(cudaStream_t)a->stream>>>(*a,*r);
        return backend_error(cudaGetLastError(),e);
    }
#endif
    if(lie_ds4_hc_writeback::selected(a->rows,a->mode)) {
        lie_status s=lie_cuda_qwen4exp_hc_grouped_kernel(a,e);if(s!=LIE_OK)return s;
        lie_ds4_hc_writeback::norm<<<dim3(10,4,a->rows),64,0,(cudaStream_t)a->stream>>>(*r,(const unsigned *)a->fault.data);
        return backend_error(cudaGetLastError(),e);
    }
    if(a->expert_output_f32)
        grouped_writeback<true,true><<<a->rows,128,0,(cudaStream_t)a->stream>>>(*a,*r);
    else
        grouped_writeback<true,false><<<a->rows,128,0,(cudaStream_t)a->stream>>>(*a,*r);
    return backend_error(cudaGetLastError(), e);
}
