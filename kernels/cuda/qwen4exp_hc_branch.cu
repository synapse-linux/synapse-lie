/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 qwen/flash_next/v1/hc.py::write_back, single branch. */
/* Fused write/norm staging adapted from feature/dgx-spark 89eb38d9,
 * hc_write_norm.cu / TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * Retain third_party/tensorfold-v061-path/LICENSE and NOTICE. Antirez retains
 * the separate BF16 product and residual-rounding boundaries. */
#include "cuda_qwen4exp_hc_branch_internal.h"
#include "hc_reduce.cuh"
#include "ds4_spark_hc_writeback.cuh"
#ifdef LIE_SPARK_HC_PARALLEL_PREFILL
#include "hc_parallel_streams.cuh"
#endif

extern "C" uint32_t lie_cuda_qwen4exp_hc_writeback_variant(void) {
    return lie_ds4_hc_writeback::selected(2048u,LIE_CUDA_QMM_PREFILL)?2u:
        lie_ds4_hc_writeback::selected(1u,LIE_CUDA_QMM_DECODE)?1u:0u;
}
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
using B=__nv_bfloat16;
constexpr unsigned HIDDEN=2560u,STREAMS=4u,CHUNKS=HIDDEN/256u,TILES=HIDDEN/512u;
__device__ __forceinline__ B round_bf16(float value) { return __float2bfloat16_rn(value); }
__device__ __forceinline__ float as_float(B value) { return __bfloat162float(value); }

__device__ __forceinline__ float norm_weight(
    const lie_cuda_qwen4exp_tensor_view &v,uint64_t index) {
    if(v.type==LIE_GGUF_F32)return ((const float *)v.encoded.data)[index];
    if(v.type==LIE_GGUF_F16)return __half2float(((const __half *)v.encoded.data)[index]);
    if(v.type==LIE_GGUF_BF16)return as_float(((const B *)v.encoded.data)[index]);
    const uint8_t *block=(const uint8_t *)v.encoded.data+(index/32u)*34u;
    return __half2float(*reinterpret_cast<const __half *>(block))*
        (float)((const int8_t *)(block+2u))[index%32u];
}

template<bool NORMALIZE>
__global__ void single_branch_writeback(lie_cuda_qwen4exp_hc_branch_args a,
    lie_cuda_qwen4exp_hc_readout_args r) {
    const unsigned row=blockIdx.x,thread=threadIdx.x;
    if(*(const unsigned *)a.fault.data)return;
    const B *branch=(const B *)a.branch.data;
    const B *inject=(const B *)a.inject.data;
    const B *hin=(const B *)a.h.data;
    B *hout=(B *)a.hout.data;
    __shared__ float warp_sums[TILES*4u];
    __shared__ float inverse;
    const unsigned lane=thread&31u,warp=thread>>5u;
    for(unsigned stream=0;stream<STREAMS;++stream) {
        const B gate=inject[(uint64_t)row*STREAMS+stream];
        float values[TILES][4];
        #pragma unroll
        for(unsigned tile=0;tile<TILES;++tile) {
            const unsigned first=tile*512u+thread*4u;
            #pragma unroll
            for(unsigned j=0;j<4u;++j) {
                const unsigned d=first+j;
                B result=round_bf16(0.0f);
                if(d<HIDDEN) {
                    const uint64_t offset=((uint64_t)row*STREAMS+stream)*HIDDEN+d;
                    const B product=round_bf16(as_float(branch[(uint64_t)row*HIDDEN+d])*as_float(gate));
                    result=round_bf16(as_float(hin[offset])+as_float(product));
                    hout[offset]=result;
                }
                values[tile][j]=as_float(result);
            }
            float sum=__fmul_rn(values[tile][1],values[tile][1]);
            sum=__fmaf_rn(values[tile][0],values[tile][0],sum);
            sum=__fmaf_rn(values[tile][2],values[tile][2],sum);
            sum=__fmaf_rn(values[tile][3],values[tile][3],sum);
            for(unsigned offset=16u;offset;offset>>=1u)
                sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset));
            if(!lane)warp_sums[tile*4u+warp]=sum;
        }
        __syncthreads();
        for(unsigned chunk=thread;chunk<CHUNKS;chunk+=blockDim.x)
            ((float *)a.pss.data)[((uint64_t)row*CHUNKS+chunk)*STREAMS+stream]=
                __fadd_rn(warp_sums[chunk*2u],warp_sums[chunk*2u+1u]);
        if constexpr(NORMALIZE) {
            if(!thread) {
                float total=0.f;
                for(unsigned chunk=0;chunk<CHUNKS;++chunk)
                    total=__fadd_rn(total,__fadd_rn(warp_sums[chunk*2u],warp_sums[chunk*2u+1u]));
                inverse=lie_hc_reduction::inverse_rms(total,1.f/(float)HIDDEN,r.epsilon);
            }
            __syncthreads();
            #pragma unroll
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
static lie_status backend(cudaError_t s,lie_error *e) {
    if(s==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "Qwen4Exp single-branch HC enqueue failed: %s",cudaGetErrorString(s));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_hc_branch_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *a,lie_error *e) {
    if(lie_ds4_hc_writeback::selected(a->rows,a->mode)) {
        lie_ds4_hc_writeback::combine<false,false><<<dim3(10,4,a->rows),64,0,(cudaStream_t)a->stream>>>(*a);
        return backend(cudaGetLastError(),e);
    }
    single_branch_writeback<false><<<a->rows,128,0,(cudaStream_t)a->stream>>>(
        *a,lie_cuda_qwen4exp_hc_readout_args{});
    return backend(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_qwen4exp_hc_branch_norm_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
#ifdef LIE_SPARK_HC_PARALLEL_PREFILL
    if(a->mode==LIE_CUDA_QMM_PREFILL&&a->rows==2048u) {
        lie_hc_parallel_streams::write_norm<false>
            <<<a->rows,lie_hc_parallel_streams::THREADS,0,(cudaStream_t)a->stream>>>(*a,*r);
        return backend(cudaGetLastError(),e);
    }
#endif
    if(lie_ds4_hc_writeback::selected(a->rows,a->mode)) {
        lie_status s=lie_cuda_qwen4exp_hc_branch_kernel(a,e);if(s!=LIE_OK)return s;
        lie_ds4_hc_writeback::norm<<<dim3(10,4,a->rows),64,0,(cudaStream_t)a->stream>>>(*r,(const unsigned *)a->fault.data);
        return backend(cudaGetLastError(),e);
    }
    single_branch_writeback<true><<<a->rows,128,0,(cudaStream_t)a->stream>>>(*a,*r);
    return backend(cudaGetLastError(),e);
}
#ifdef LIE_CUDA_NUMERIC_TESTS
extern "C" lie_status lie_test_qwen4exp_hc_branch_original(
    const lie_cuda_qwen4exp_hc_branch_args *a,lie_error *e) {
    single_branch_writeback<false><<<a->rows,128,0,(cudaStream_t)a->stream>>>(
        *a,lie_cuda_qwen4exp_hc_readout_args{});
    return backend(cudaGetLastError(),e);
}
#endif
