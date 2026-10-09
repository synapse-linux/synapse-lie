/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SLOTS_H
#define LIE_CUDA_QWEN_SLOTS_H
#include "lie/cuda_qwen_gdn.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_SLOTS_ABI 1u
typedef enum { LIE_QS_I32=1,LIE_QS_I64,LIE_QS_BF16,LIE_QS_F32,LIE_QS_I16,LIE_QS_F16,LIE_QS_I8,LIE_QS_U8 } lie_cuda_qwen_slot_dtype;
typedef struct { uint32_t rank,shape[5],dtype,zero;uint64_t bytes; } lie_cuda_qwen_slot_tensor;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,depth,prefill_rows,capacity,kv_bits,converged;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_slots_options;
typedef struct {
    uint32_t linear_layers,attention_layers,has_mtp,initial_capacity,rows,history_rows;
    uint32_t linear_index[LIE_QWEN_MLX_LAYERS],attention_index[LIE_QWEN_MLX_LAYERS];
    lie_cuda_qwen_slot_tensor pos,rope_delta,conv,rec,scratch[LIE_QWEN_MLX_LAYERS][4],ple_tail,mtp_pos;
    lie_cache_plane cache_planes[6];
    lie_cache_storage_options base_options,head_options;
    lie_cache_storage_plan base_plan,head_plan;
    uint64_t fixed_bytes,initial_bytes,admitted_bytes,metadata_bytes,accounted_cache_bytes;
} lie_cuda_qwen_slot_layout;
typedef struct {
    lie_cuda_qwen_slots_options options;
    lie_cuda_qwen_buffers_group_layout buffers;
    lie_cuda_qwen_gdn_sizes gdn;
    lie_cuda_qwen_slot_layout state;
    uint64_t initial_device_bytes,admitted_device_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_slots_layout;
typedef struct {
    lie_cuda_span pos,rope_delta,conv,rec,scratch[LIE_QWEN_MLX_LAYERS][4],ple_tail,mtp_pos;
    lie_cuda_span cache[LIE_QWEN_MLX_LAYERS][6],head_cache[6];
    /* HOST State fields are mutable under the exclusive State loan. The
     * numerical commit advances them after submitting the same-queue work. */
    uint32_t *cur;
    int64_t *history;
} lie_cuda_qwen_slot_view;
typedef struct lie_cuda_qwen_slots lie_cuda_qwen_slots;
typedef struct {
    const lie_cuda_qwen_slots_layout *layout;
    const lie_cuda_qwen_slot_view *states;
    lie_cuda_qwen_buffers_view buffers[LIE_QWB_GROUP_COUNT];
    lie_cuda_qwen_gdn_view gdn;
    void *stream;
} lie_cuda_qwen_slots_view;
typedef struct { uint32_t holds,failed,closing,constructed_slots; } lie_cuda_qwen_slots_status;
/* Original MultiDecoder startup: buf, optional mbuf, pbuf, shared GDN Scratch,
 * then every State. A State owns one contiguous convolution tensor, two
 * contiguous recurrent banks, four separate per-linear-layer scratch tensors
 * at depth+1 rows, base caches, one PLE tail, an always-present MTP position,
 * then optional head caches. Head storage does not implement MTP/vision.
 * All group budgets are admitted before backend work. Native pool physical
 * segment overhead is separately bounded by its owner, not a fit claim. */
lie_status lie_cuda_qwen_slots_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_slots_options *,lie_cuda_qwen_slots_layout *,lie_error *);
/* Original independent serial State only: exactly one State, full initial
 * capacity and depth+1 replay rows; no Buffers or shared MultiDecoder Scratch.
 * The dedicated Engine supplies max(8,depth+1) via this row bound. Its twin
 * still has the original model's MTP cache even though it has no MTP buffer.
 * Existing slots/options/layout ABIs and MultiDecoder constructors stay intact. */
lie_status lie_cuda_qwen_slots_state_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_slots_options *,lie_cuda_qwen_slots_layout *,lie_error *);
/* One existing shared allocator/compute queue. No new worker/stream/event or
 * per-State startup drain. Initialization is submitted, not HOST-completed;
 * consumers must stay on this queue. Partial failure retains a poisoned owner. */
lie_status lie_cuda_qwen_slots_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_slots_options *,lie_cuda_memory *,lie_cuda_qwen_slots **,lie_error *);
lie_status lie_cuda_qwen_slots_state_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_slots_options *,lie_cuda_memory *,lie_cuda_qwen_slots **,lie_error *);
/* A whole-group loan, including immutable metadata and all mutable tensors.
 * Caller must retire actual GPU/I/O consumers before release. A hold counter
 * is not a device completion proof. No collective graph is selected here. */
lie_status lie_cuda_qwen_slots_hold(lie_cuda_qwen_slots *,lie_cuda_qwen_slots_view *,lie_error *);
lie_status lie_cuda_qwen_slots_release(lie_cuda_qwen_slots *,lie_error *);
lie_status lie_cuda_qwen_slots_snapshot(lie_cuda_qwen_slots *,lie_cuda_qwen_slots_status *,lie_error *);
/* Refuse consumers/active GDN frontiers before releasing any state. Drain and
 * retirement failures retain all remaining resources for checked retry. */
lie_status lie_cuda_qwen_slots_close(lie_cuda_qwen_slots **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
