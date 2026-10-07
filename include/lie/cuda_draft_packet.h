/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DRAFT_PACKET_H
#define LIE_CUDA_DRAFT_PACKET_H
#include "lie/cuda_memory.h"
#include "lie/cuda_topk.h"
#include "lie/cuda_row_reduce.h"
#include "lie/draft.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_DRAFT_PACKET_ABI 1u
typedef struct lie_cuda_draft_packet lie_cuda_draft_packet;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_draft_sampler_options sampler;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_draft_packet_options;
typedef struct {
    uint32_t rows,columns,k;
    lie_cuda_topk_sizes topk;
    lie_cuda_row_reduce_sizes reduce;
    uint64_t bf16_offset,f32_offset,values_offset,indices_offset,index_f32_offset;
    uint64_t maximum_offset,column_offset,column_f32_offset,lse_offset;
    uint64_t topk_offset,reduce_offset,packet_offset,packet_bytes,readback_bytes,arena_bytes;
} lie_cuda_draft_packet_layout;
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint32_t max_rows,vocabulary,maximum_k;
} lie_cuda_draft_packet_sizes;
/* Independent model/platform/client-neutral CUDA candidate owner. Shared C17
 * memory owns its queue/arena. Construction queries actual device attributes
 * and CUB temporary sizes for every admitted cohort, before inference. The
 * immutable physical-ID map is borrowed through close. Errors can retain a
 * partially constructed handle, which close must retire. No model is loaded. */
lie_status lie_cuda_draft_packet_create(lie_cuda_memory *,const lie_cuda_draft_packet_options *,lie_cuda_draft_packet **,lie_error *);
/* Additive world1 Engine.sample_draft owner. Same ABI1 construction/options;
 * physical slot settings are copied, only one source/head row is submitted.
 * Positive top_k0 admits the full draft vocabulary. Submit below selects the
 * original F32 -> LSE -> (first-max OR unsorted top-k) -> exact serial packet
 * -> ONE readback. It does not implement confidence0 Engine.sample/mapped. */
lie_status lie_cuda_draft_initial_packet_create(lie_cuda_memory *,const lie_cuda_draft_packet_options *,lie_cuda_draft_packet **,lie_error *);
lie_status lie_cuda_draft_packet_snapshot(lie_cuda_draft_packet *,lie_cuda_draft_packet_sizes *,lie_error *);
/* HOST metadata only, original F32 cohort shapes. All output is atomic. */
lie_status lie_cuda_draft_packet_plan(uint32_t,uint32_t,uint32_t,
    const lie_cuda_topk_device *,const lie_cuda_row_reduce_device *,lie_cuda_draft_packet_layout *,lie_error *);
lie_status lie_cuda_draft_initial_packet_plan(uint32_t columns,uint32_t k,uint32_t greedy,
    const lie_cuda_topk_device *,const lie_cuda_row_reduce_device *,lie_cuda_draft_packet_layout *,lie_error *);
/* Enqueue original optional BF16 row filtering, F32 conversion, top-k,
 * max/logsumexp, two I64->F32 conversions, concatenation and ONE packet/status
 * D2H. Selected rows are ascending/unique, as original keep_rows; physical slot
 * and absolute RNG position order are retained. Copies HOST metadata by value.
 * No query/allocation/worker/event/wait/State publication occurs in submit.
 * Guard suppresses numeric accesses; final status is still copied. Partial
 * failures retain every DEVICE/HOST loan and poison the owner until close. */
lie_status lie_cuda_draft_packet_submit(lie_cuda_draft_packet *,lie_cuda_span,uint32_t,
    const uint32_t *,const uint32_t *,const uint64_t *,uint32_t,lie_cuda_span,lie_error *);
/* Call ONLY after the enclosing same-queue completion is observed/retired.
 * Reads the completed small packet, maps IDs and runs original HOST sampling.
 * Output is atomic. Does not query/wait for CUDA or read full-row HOST logits. */
lie_status lie_cuda_draft_packet_sample_retired(lie_cuda_draft_packet *,lie_draft_pick *,uint32_t,lie_error *);
/* Idle construction/owner cleanup. Caller must establish its same-queue
 * completion or successful drain BEFORE close, including partial failure.
 * Close adds no synchronization. On failure it retains the handle/loans. */
lie_status lie_cuda_draft_packet_close_retired(lie_cuda_draft_packet **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
