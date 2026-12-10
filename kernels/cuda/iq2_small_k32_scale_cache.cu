// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from the qualified K16-small/compact48 composition and streamed decoder.
// Add eight original FP32 scales for small16/32; retain the accepted large cache.
// Original exceptional arithmetic, packed RNE, route ownership and barriers stay.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "experts.cuh"
#include "spark_decode_tile.cuh"
#include "qwen4exp_quant_tile.cuh"
#include "iq2_pair_rne.cuh"
#include "cuda_spark_prefill_policy.h"
#include "cuda_spark_iq2_streamed.h"
#include "cuda_spark_iq2_row_tiles.h"
#include "cuda_spark_iq2_large_bound.h"
#include "cuda_spark_q2_tail.h"
#include "qwen4exp_iq2xxs_grid.cuh"
#include "qwen4exp_iq2xxs_bf16_grid.cuh"
#ifndef LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE
#define LIE_SPARK_IQ2_PREFILL_COFACTOR_TABLE 0
#endif
#ifndef LIE_SPARK_IQ2_PREFILL_COLUMN_WARPS
#define LIE_SPARK_IQ2_PREFILL_COLUMN_WARPS 1
#endif
namespace {
#define LIE_IQ2_ROW_K32_SCALE_CACHE 1
#define LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE 1
#include "q2_expert_prefill_helpers.cuh"
#include "iq2_streamed_k32_helpers.cuh"
#include "iq2_k32_scale_cache.cuh"
#include "iq2_small_k32_scale_cache.cuh"
template<unsigned ACTIVE_ROWS>
__global__ void iq2_gate_up_small_k32_scale_cache_parent_small_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const uint8_t *__restrict__ packed_weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,__nv_bfloat16 *__restrict__ output,
    uint32_t output_rows_runtime,uint32_t physical_k_runtime,uint32_t input_stride,
    uint32_t top_k_runtime,uint32_t experts_runtime,uint32_t shared_expert_id_runtime,
    float swiglu_limit,uint32_t route_tile,uint32_t groups_per_item,uint32_t *status,
    const uint8_t *shared_w0,const uint8_t *shared_w1,uint32_t iq2_tile_bytes) {
    static_assert(ACTIVE_ROWS==16u||ACTIVE_ROWS==32u,"Fixed small-row bucket");
    // The typed owner validates these constants before any enqueue. Match the
    // retained small entry's inlined arguments, not a broader runtime shape.
    constexpr uint32_t output_rows_arg=640u,physical_k_arg=2560u,top_k_arg=11u,
        experts_arg=512u,shared_expert_id_arg=512u;
    (void)output_rows_runtime;(void)physical_k_runtime;(void)top_k_runtime;
    (void)experts_runtime;(void)shared_expert_id_runtime;
#define LIE_IQ2_ROW_PAIR_RNE true
#define LIE_IQ2_ROW_WIDE_M48 false
#define LIE_IQ2_ROW_UNROLL_K16 1
#include "iq2_streamed_row_item_body.cuh"
#undef LIE_IQ2_ROW_UNROLL_K16
#undef LIE_IQ2_ROW_WIDE_M48
#undef LIE_IQ2_ROW_PAIR_RNE
}

template<unsigned ROWS>
static cudaError_t launch_iq2_small_k32_scale_cache_row(const lie_cuda_qwen4exp_gate_up_args *a,
    const lie_cuda_qwen4exp_gate_up_sizes &sizes) {
    iq2_gate_up_small_k32_scale_cache_parent_small_prefill<ROWS><<<
        dim3(sizes.grid_output,sizes.grid_groups),
        lie_spark_iq2_row_threads(ROWS),lie_spark_iq2_row_shared(ROWS),
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16 *>(a->x.data),
        static_cast<const uint8_t *>(a->gate_weights.data),
        static_cast<const uint8_t *>(a->up_weights.data),
        static_cast<const uint8_t *>(a->packed_gate_up.data),
        static_cast<const int32_t *>(a->route_plan.items.data),
        static_cast<const int32_t *>(a->route_plan.members.data),
        static_cast<const int32_t *>(a->route_plan.counts.data),
        static_cast<__nv_bfloat16 *>(a->output.data),a->output_rows,a->physical_k,
        a->input_stride,a->top_k,a->experts,a->shared_expert_id,a->swiglu_limit,
        sizes.route_plan.tile,1u,static_cast<uint32_t *>(a->status.data),nullptr,nullptr,
        lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
    return cudaGetLastError();
}

} // namespace

extern "C" lie_status lie_cuda_iq2_small_k32_scale_cache_prepare(lie_error *error) {
    auto small=[](auto function,int bytes) {
        cudaError_t code=cudaFuncSetAttribute(function,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        cudaFuncAttributes attrs{};
        if(code==cudaSuccess)code=cudaFuncGetAttributes(&attrs,function);
        if(code==cudaSuccess&&(attrs.maxThreadsPerBlock<128||
            attrs.maxDynamicSharedSizeBytes<bytes))return cudaErrorInvalidConfiguration;
        return code;
    };
    cudaError_t code=small(iq2_gate_up_small_k32_scale_cache_parent_small_prefill<16u>,10240);
    if(code==cudaSuccess)code=small(iq2_gate_up_small_k32_scale_cache_parent_small_prefill<32u>,13312);
    if(code==cudaSuccess)return LIE_OK;
    if(error)snprintf(error->message,sizeof(error->message),
        "IQ2 small-row K32 FP32 scale cache preparation: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_iq2_small_k32_scale_cache_small_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *a,
    const lie_cuda_qwen4exp_gate_up_sizes *sizes,lie_error *error) {
    cudaError_t code=cudaMemsetAsync(a->status.data,0,sizeof(uint32_t),
        static_cast<cudaStream_t>(a->stream));
    if(code==cudaSuccess)code=launch_iq2_small_k32_scale_cache_row<16u>(a,*sizes);
    if(code==cudaSuccess)code=launch_iq2_small_k32_scale_cache_row<32u>(a,*sizes);
    if(code==cudaSuccess)return LIE_OK;
    if(error)snprintf(error->message,sizeof(error->message),
        "IQ2 accepted small-row enqueue: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
