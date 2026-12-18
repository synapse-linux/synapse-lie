// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from q2_row_dispatch.cu. One CTA-uniform entry dispatches the same
// typed row bodies with stride640/top11/experts512/shared512 constants.
// Original Q2 decoding, row choices and ordered arithmetic stay exact.
// Execution provenance: pinned TensorFold/MiaAI Spark helpers and DS4 ports;
// see third_party/{TensorFold-LICENSE,MiaAI-TensorFold-LICENSE,ds4-spark-top5/LICENSE}.
// CUDA execution of original Antirez IQ2_XXS/Q2_K expert bytes or optional
// lossless 32-row sidecars for prefill and decode. Original resident bytes
// remain available for fallback. The IQ2 codebook is hash-verified upstream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include "cuda_spark_q2_native_params.h"
#include "cuda_spark_q2_code_window.h"
#include "cuda_spark_q2_fragment_rows48.h"
#include "cuda_spark_q2_row_tiles.h"
#include "experts.cuh"
#include "spark_decode_tile.cuh"
#include "qwen4exp_quant_tile.cuh"
#include "iq2_pair_rne.cuh"
#include "cuda_spark_prefill_policy.h"
#include "cuda_spark_q2_tail.h"
#include "qwen4exp_iq2xxs_grid.cuh"

#define LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE 0
#define LIE_SPARK_Q2_PREFILL_COMPACT_TAIL 1
#define LIE_Q2_CODE_WINDOW 1
#define LIE_Q2_FRAGMENT_PAIR_RNE 1
#define LIE_Q2_FRAGMENT_ROWS48 1
#define LIE_Q2_FULL_OUTPUT_GRID 1
#define LIE_Q2_ACTIVE_ROW_TILES 1

namespace {
enum { LIE_SPARK_Q2_COLUMN_WM=1u, LIE_SPARK_Q2_COLUMN_WN=8u };
enum { LIE_Q2_FULL_N=2560u, LIE_Q2_FULL_BN=128u, LIE_Q2_FULL_COLUMNS=20u };
constexpr unsigned Q2_NATIVE_THREADS=256u;
constexpr unsigned Q2_NATIVE_MAX_ROWS=64u;
#include "q2_expert_prefill_helpers.cuh"
#include "q2_fragment_rows48_scalar.cuh"
#include "q2_register_routes.cuh"

template<unsigned ROWS>
__device__ __forceinline__ void q2_down_native_row_item(const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,void *__restrict__ output,
    uint32_t *status,const uint8_t *packed_weights) {
    constexpr uint32_t input_stride=640u,top_k=11u,experts=512u,shared_expert_id=512u;
    constexpr uint32_t input_per_route=1u,output_bf16=1u;
    constexpr bool PIPELINED=true,PACKED=true,SHARED=false,COLUMN_WARPS=true;
    constexpr int BM=ROWS,BN=128,X_STAGES=2,W_STAGES=2,TILE_K=32;
    constexpr uint32_t output_rows=2560u,physical_k=768u,logical_k=640u;
    constexpr uint32_t weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K;
    constexpr uint32_t route_tile=64u,groups_per_item=1u;
    const uint8_t *shared_w0=nullptr,*shared_w1=nullptr;
#define LIE_Q2_KEEP_OUTER_LOOP_ROLLED 1
#define LIE_Q2_REGISTER_ROUTES 1
#define LIE_Q2_REGISTER_ROUTES_K32 1
#define LIE_Q2_PAIR_OUTPUT_STORES 1
#include "q2_expert_prefill_body.cuh"
#undef LIE_Q2_PAIR_OUTPUT_STORES
#undef LIE_Q2_REGISTER_ROUTES_K32
#undef LIE_Q2_REGISTER_ROUTES
#undef LIE_Q2_KEEP_OUTER_LOOP_ROLLED
}
// Test only the same producer fault/item boundaries as the parent before
// reading the row count. All branch decisions are CTA-uniform.
__device__ __forceinline__ bool q2_row_count(const int32_t *items,
    const int32_t *counts,uint32_t *status,uint32_t &count) {
    if(__ldg(counts+2)) {
        if(threadIdx.x==0)atomicOr(status,1u);
        return false;
    }
    if(blockIdx.y>=(uint32_t)__ldg(counts))return false;
    count=(uint32_t)__ldg(items+3u*blockIdx.y+2u);
    return true;
}
// Fixed N128 grid. Each CTA takes the original 16/32/48/64-row branch.
__global__ void __maxnreg__(80)
q2_down_native_code_window_prefill(const __nv_bfloat16 *__restrict__ x,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,void *__restrict__ output,
    uint32_t *status,const uint8_t *packed_weights) {
    uint32_t count=0;
    if(!q2_row_count(items,counts,status,count))return;
    switch(lie_spark_q2_row_bucket(count)) {
    case 16u:q2_down_native_row_item<16u>(x,nullptr,items,members,counts,output,status,packed_weights);break;
    case 32u:q2_down_native_row_item<32u>(x,nullptr,items,members,counts,output,status,packed_weights);break;
    case 48u:q2_down_native_row_item<48u>(x,nullptr,items,members,counts,output,status,packed_weights);break;
    case 64u:q2_down_native_row_item<64u>(x,nullptr,items,members,counts,output,status,packed_weights);break;
    }
}
} // namespace
extern "C" lie_status lie_cuda_q2_native_params_prepare(lie_error *e) {
    int device=-1;cudaDeviceProp properties{};
    cudaError_t code=cudaGetDevice(&device);
    if(code==cudaSuccess)code=cudaGetDeviceProperties(&properties,device);
    if(code==cudaSuccess&&(properties.major!=12||properties.minor!=1||properties.multiProcessorCount!=48))return LIE_UNSUPPORTED;
    auto prepare=[&](auto function,uint32_t bytes) {
        cudaError_t rc=cudaFuncSetAttribute(function,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes);
        cudaFuncAttributes attrs{};
        if(rc==cudaSuccess)rc=cudaFuncGetAttributes(&attrs,function);
        if(rc==cudaSuccess&&(attrs.maxThreadsPerBlock<(int)Q2_NATIVE_THREADS||
            attrs.maxDynamicSharedSizeBytes<(int)bytes||
            (uint64_t)attrs.numRegs*Q2_NATIVE_THREADS>(uint64_t)properties.regsPerBlock))
            return cudaErrorInvalidConfiguration;
        return rc;
    };
    if(code==cudaSuccess)code=prepare(q2_down_native_code_window_prefill,lie_spark_q2_row_shared(Q2_NATIVE_MAX_ROWS));
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Q2 native-parameter preparation failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_q2_native_params_enqueue_validated(
    const lie_cuda_qwen4exp_expert_args *a,
    const lie_cuda_qwen4exp_expert_sizes *sizes,uint32_t clear_status,lie_error *e) {
    const cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    cudaError_t code=clear_status?cudaMemsetAsync(a->status.data,0,sizeof(uint32_t),stream):cudaSuccess;
    if(code==cudaSuccess) {
        q2_down_native_code_window_prefill<<<dim3(LIE_Q2_FULL_COLUMNS,
            sizes->grid_groups),Q2_NATIVE_THREADS,
            lie_spark_q2_row_shared(Q2_NATIVE_MAX_ROWS),stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const int32_t *>(a->route_plan.items.data),
            static_cast<const int32_t *>(a->route_plan.members.data),
            static_cast<const int32_t *>(a->route_plan.counts.data),a->output.data,
            static_cast<uint32_t *>(a->status.data),
            static_cast<const uint8_t *>(a->packed_weights.data));
        code=cudaGetLastError();
    }
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Q2 native-parameter enqueue failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
