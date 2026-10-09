/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_CACHE_PREFIX_H
#define LIE_CUDA_QWEN_CACHE_PREFIX_H
#include "lie/cuda_qwen_slots.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_CACHE_PREFIX_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,position,mtp_length,index_ratio;
    uint32_t source_position,source_mtp_length,destination_capacity;
    const lie_cuda_qwen_slot_layout *source_layout,*destination_layout;
    const lie_cuda_qwen_slot_view *source,*destination;
    void *stream;
} lie_cuda_qwen_cache_prefix_args;
/* State.copy_prefix numerical payload shared by model families. Copy accepted
 * K/V, optional quantized scales, index rows and FLOOR complete pools on one
 * queue. Callers own State/fault/lease admission and later snapshot restore. */
lie_status lie_cuda_qwen_cache_prefix_enqueue(
    const lie_cuda_qwen_cache_prefix_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
