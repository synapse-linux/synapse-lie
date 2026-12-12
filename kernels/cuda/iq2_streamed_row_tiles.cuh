// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from iq2_streamed_k32_prefill.cuh. Same compressed ring, original
// BF16 reconstruction and per-output K/MMA/FMA order. One disjoint consumer
// per producer item, bucketed by its actual row count; no route compaction.
// Each selected item is processed once, never split into overlapping tiles.
template<unsigned ACTIVE_ROWS>
__global__ void iq2_gate_up_streamed_row_tile_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const uint8_t *__restrict__ packed_weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,__nv_bfloat16 *__restrict__ output,
    uint32_t output_rows_arg,uint32_t physical_k_arg,uint32_t input_stride,
    uint32_t top_k_arg,uint32_t experts_arg,uint32_t shared_expert_id_arg,
    float swiglu_limit,uint32_t route_tile,uint32_t groups_per_item,uint32_t *status,
    const uint8_t *shared_w0,const uint8_t *shared_w1,uint32_t iq2_tile_bytes) {
#include "iq2_streamed_row_item_body.cuh"
}

#if defined(LIE_SPARK_IQ2_PREFILL_FUSED_LARGE) && LIE_SPARK_IQ2_PREFILL_FUSED_LARGE
template<unsigned ACTIVE_ROWS,bool PAIR_RNE=false,bool WIDE_M48=false>
__device__ __forceinline__ void iq2_gate_up_streamed_row_item(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const uint8_t *__restrict__ packed_weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,__nv_bfloat16 *__restrict__ output,
    uint32_t output_rows_arg,uint32_t physical_k_arg,uint32_t input_stride,
    uint32_t top_k_arg,uint32_t experts_arg,uint32_t shared_expert_id_arg,
    float swiglu_limit,uint32_t route_tile,uint32_t groups_per_item,uint32_t *status,
    const uint8_t *shared_w0,const uint8_t *shared_w1,uint32_t iq2_tile_bytes) {
#define LIE_IQ2_ROW_PAIR_RNE PAIR_RNE
#define LIE_IQ2_ROW_WIDE_M48 WIDE_M48
#include "iq2_streamed_row_item_body.cuh"
#undef LIE_IQ2_ROW_WIDE_M48
#undef LIE_IQ2_ROW_PAIR_RNE
}
#endif
