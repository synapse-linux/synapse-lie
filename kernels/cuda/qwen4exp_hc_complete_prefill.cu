// SPDX-License-Identifier: MIT AND Apache-2.0
// HC arithmetic/source: matrixfede/ds4@31a4f814 and hc_gate_literal.cu.
// Fragment staging helpers: TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Imported from 7382bac210, hc_weight_stage_mma_complete_prefill.cu.
// See third_party/ds4-spark-top5/LICENSE,
// third_party/tensorfold-v061-path/{LICENSE,NOTICE} and third_party/TensorFold-LICENSE.
// Composition of the qualified weight-stage producer with documented direct
// MMA result ownership. Versus the selected weight-stage parent, remove only
// the shared F32 result transpose and its result-tile barriers. Preserve native
// F16 values, high/low components, K16/stream order, BF16 gate and quarter scale.
#include "cuda_spark_hc_complete.h"
#include "ds4_spark_decode.cuh"
#include "hc_bf16_gate_literal.cuh"
#include "hc_quarter.cuh"
#include "qmm_frag.cuh"
#define pack_half_components hc_weight_stage_mma_complete_pack_half_components
#include "ds4_spark_native_prefill.cuh"
#undef pack_half_components
#include <cstdio>
namespace lie_hc_weight_stage_mma_complete {
using B=__nv_bfloat16;

// Same lane ownership as the retained complete-tile module.
__device__ __forceinline__ unsigned weight_row(unsigned tid) {
    return (tid/32u%4u)*16u+tid%16u;
}
__device__ __forceinline__ unsigned weight_column(unsigned tid) {
    return (tid/16u%2u)*8u;
}
__device__ __forceinline__ unsigned output_channel(unsigned tid,unsigned element) {
    return (tid/32u%4u)*16u+(tid%32u)/4u+(element/2u)*8u;
}
__device__ __forceinline__ unsigned output_token(unsigned tid,unsigned fragment,unsigned element) {
    return (tid/128u)*32u+fragment*8u+(tid%4u)*2u+(element%2u);
}
// Explicit F16, not the BF16 opcode of qmm_frag::mma. Operands carry native
// half bits unchanged. Layout: NVIDIA PTX ISA, mma.m16n8k16 floating fragments.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
__device__ __forceinline__ void mma(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__global__ __launch_bounds__(256,3) void prefill(void *out,const __half *xh,const __half *xl,
    const __half *w,const float *scales,unsigned K,unsigned M,
    const B *normed,B *projected) {
    const unsigned tid=threadIdx.x,lane=tid%32u,warp=tid/32u;
    const unsigned m0=blockIdx.x*64u,t0=blockIdx.y*64u;
    __shared__ __align__(32) __half data[3][64][72];
    float mixed[4][4]={};
    for(unsigned stream=0;stream<4u;++stream) {
        float hi[4][4]={},lo[4][4]={};
        for(unsigned k0=0;k0<K;k0+=64u) {
            for(unsigned i=tid*8u;i<4096u;i+=2048u) {
                const unsigned r=i/64u,k=i%64u;
                const uint64_t at=(uint64_t)(t0+r)*K+k0+k;
                lie_ds4_spark::copy16(&data[0][r][k],xh+at,true);
                lie_ds4_spark::copy16(&data[1][r][k],xl+at,true);
                const uint64_t weight_at=((uint64_t)stream*M+m0+r)*K+k0+k;
                lie_ds4_spark::copy16(&data[2][r][k],w+weight_at,true);
            }
            qmm_frag::commit();qmm_frag::wait<0>();__syncthreads();
            for(unsigned k=0;k<64u;k+=16u) {
                // The same F16 A fragment, staged once for both token bands.
                // x4 assigns eight row addresses to each8x8 matrix in the
                // documented m16k16 A layout. No padding is an operand.
                uint32_t a[4];
                qmm_frag::ldmatrix4(a,&data[2][weight_row(tid)]
                    [k+weight_column(tid)]);
                #pragma unroll
                for(unsigned j=0;j<4u;++j) {
                    const unsigned token=(warp/4u)*32u+j*8u+(lane%8u);
                    const unsigned column=k+((lane/8u)%2u)*8u;
                    uint32_t bh[2],bl[2];
                    qmm_frag::ldmatrix2(bh,&data[0][token][column]);
                    qmm_frag::ldmatrix2(bl,&data[1][token][column]);
                    mma(hi[j],a,bh);mma(lo[j],a,bl);
                }
            }
            __syncthreads(); /* Last shared readers retire before reuse. */
        }
        #pragma unroll
        for(unsigned j=0;j<4u;++j) {
            #pragma unroll
            for(unsigned e=0;e<4u;++e) {
                const unsigned m=m0+output_channel(tid,e);
                const unsigned t=t0+output_token(tid,j,e);
                hi[j][e]+=lo[j][e]*0x1p-12f;
                const B rounded=__float2bfloat16_rn(hi[j][e]*scales[t]);
                const uint64_t at=((uint64_t)t*4u+stream)*M+m;
                if(projected)projected[at]=rounded;
                const float gate=__bfloat162float(lie_hc_bf16_gate_literal::lookup(rounded));
                mixed[j][e]=__fadd_rn(mixed[j][e],__bfloat162float(
                    __float2bfloat16_rn(gate*__bfloat162float(normed[at]))));
            }
        }
        // Epilogue reads only registers/global memory. The preceding K-tile
        // barrier already retired every shared reader; no result-tile barrier.
    }
    #pragma unroll
    for(unsigned j=0;j<4u;++j) {
        #pragma unroll
        for(unsigned e=0;e<4u;++e) {
            const unsigned m=m0+output_channel(tid,e);
            const unsigned t=t0+output_token(tid,j,e);
            static_cast<B *>(out)[(uint64_t)t*M+m]=
                __float2bfloat16_rn(lie_hc_quarter::scale(mixed[j][e]));
        }
    }
}
}
extern "C" lie_status lie_cuda_hc_complete_enqueue_validated(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    auto *hi=static_cast<__half *>(a->q8_partials.data);
    auto *lo=hi+LIE_SPARK_HC_COMPLETE_ROWS*320u;
    auto *scales=reinterpret_cast<float *>(lo+LIE_SPARK_HC_COMPLETE_ROWS*320u);
    const auto stream=static_cast<cudaStream_t>(a->stream);
    lie_ds4_spark::hc_weight_stage_mma_complete_pack_half_components<<<a->rows,256,0,stream>>>(
        scales,hi,lo,static_cast<const __nv_bfloat16 *>(a->activations.data),320u,320u);
    cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess) {
        lie_hc_weight_stage_mma_complete::prefill<<<dim3(40u,32u),256,0,stream>>>(a->mixed.data,
            hi,lo,static_cast<const __half *>(a->up.encoded.data),scales,
            320u,2560u,static_cast<const __nv_bfloat16 *>(a->normed.data),
            static_cast<__nv_bfloat16 *>(a->up_output.data));
        code=cudaGetLastError();
    }
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"HC staged-MMA enqueue: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_hc_complete_prepare(lie_error *e) {
    cudaFuncAttributes attributes;
    cudaError_t code=cudaFuncGetAttributes(&attributes,
        lie_ds4_spark::hc_weight_stage_mma_complete_pack_half_components);
    if(code==cudaSuccess)code=cudaFuncGetAttributes(&attributes,
        lie_hc_weight_stage_mma_complete::prefill);
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"HC complete-tile prefill preparation: %s",
        cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
