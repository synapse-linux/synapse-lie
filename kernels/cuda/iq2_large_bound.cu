// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from iq2_small_k32_scale_cache.cu and iq2_compact48_entry.cuh.
// Same original compressed decoder and MMA body; large entry only.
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
#define LIE_IQ2_ROW_READONLY_ROUTES 1
#define LIE_IQ2_ROW_LARGE_K128 1
#define LIE_IQ2_ROW_WARP_INPUT_ROWS 1
#define LIE_IQ2_ROW_K32_SCALE_CACHE 1
#define LIE_IQ2_ROW_SMALL_K32_SCALE_CACHE 1
#define iq2_gate_up_large_bound_prefill iq2_gate_up_large_k128_warp_input_rows_prefill
#include "q2_expert_prefill_helpers.cuh"
#include "iq2_readonly_routes.cuh"
#include "iq2_warp_input_rows.cuh"
#include "iq2_streamed_k32_helpers.cuh"
#include "iq2_streamed_k128_helpers.cuh"
#include "iq2_k32_scale_cache.cuh"
#include "iq2_small_k32_scale_cache.cuh"
#define LIE_SPARK_IQ2_PREFILL_FUSED_LARGE 1
#include "iq2_streamed_row_tiles.cuh"
#include "iq2_large_bound_entry.cuh"
} // namespace

extern "C" lie_status lie_cuda_iq2_large_bound_prepare(lie_error *error) {
    int device=-1;cudaDeviceProp prop{};
    cudaError_t code=cudaGetDevice(&device);
    if(code==cudaSuccess)code=cudaGetDeviceProperties(&prop,device);
    if(code!=cudaSuccess) {
        if(error)snprintf(error->message,sizeof(error->message),
            "IQ2 large-bound device query: %s",cudaGetErrorString(code));
        return LIE_BACKEND_FAILED;
    }
    if(prop.major!=12||prop.minor!=1)return LIE_UNSUPPORTED;
    code=prepare_iq2_large_bound();
    cudaFuncAttributes attr{};
    if(code==cudaSuccess)code=cudaFuncGetAttributes(&attr,iq2_gate_up_large_bound_prefill);
    if(code!=cudaSuccess) {
        if(error)snprintf(error->message,sizeof(error->message),
            "IQ2 large-bound setup: %s",cudaGetErrorString(code));
        return LIE_BACKEND_FAILED;
    }
    if((uint64_t)attr.numRegs*256u>(uint64_t)prop.regsPerBlock)return LIE_UNSUPPORTED;
    return LIE_OK;
}

extern "C" lie_status lie_cuda_iq2_large_bound_enqueue_validated(
    const lie_cuda_qwen4exp_gate_up_args *a,
    const lie_cuda_qwen4exp_gate_up_sizes *sizes,lie_error *error) {
    iq2_gate_up_large_bound_prefill<<<
        dim3(sizes->grid_output,sizes->grid_groups),256u,LIE_IQ2_LARGE_K128_SHARED_BYTES,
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
        sizes->route_plan.tile,1u,static_cast<uint32_t *>(a->status.data),nullptr,nullptr,
        lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
    const cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess)return LIE_OK;
    if(error)snprintf(error->message,sizeof(error->message),
        "IQ2 large-bound enqueue: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
