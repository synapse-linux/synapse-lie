/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MAPPED_SAMPLE_H
#define LIE_CUDA_MAPPED_SAMPLE_H
#include "lie/cuda_draft_packet.h"
#include "lie/cuda_completion.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_mapped_sample lie_cuda_mapped_sample;
typedef struct {
    uint32_t abi_version,struct_bytes,columns,physical_vocabulary,slots;
    const lie_draft_sampling *sampling;
    lie_cuda_span map; /* Immutable original DEVICE I64 map; borrowed. */
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_mapped_sample_options;
typedef struct {uint64_t device_bytes,pinned_bytes,metadata_bytes;uint32_t columns,maximum_k,slots;} lie_cuda_mapped_sample_sizes;
/* Original world1 sample_mapped. Greedy uses BF16 argmax and DEVICE map
 * indexing before physical-I64 readback. Positive sampling always uses F32
 * unsorted topk (including full width), VALUES readback first, then DEVICE
 * indexing and physical-ID readback. Same borrowed completion/queue. */
lie_status lie_cuda_mapped_sample_create(lie_cuda_memory *,lie_cuda_completion *,const lie_cuda_mapped_sample_options *,lie_cuda_mapped_sample **,lie_error *);
lie_status lie_cuda_mapped_sample_sizes_get(lie_cuda_mapped_sample *,lie_cuda_mapped_sample_sizes *,lie_error *);
lie_status lie_cuda_mapped_sample_begin(lie_cuda_mapped_sample *,lie_cuda_span logits,lie_cuda_span guard,uint32_t slot,uint64_t position,lie_error *);
lie_status lie_cuda_mapped_sample_observe(lie_cuda_mapped_sample *,uint32_t *ready,lie_error *);
lie_status lie_cuda_mapped_sample_take(lie_cuda_mapped_sample *,int32_t *token,lie_error *);
lie_status lie_cuda_mapped_sample_abort(lie_cuda_mapped_sample *,lie_error *);
lie_status lie_cuda_mapped_sample_close(lie_cuda_mapped_sample **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
