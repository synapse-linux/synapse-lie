/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SAMPLING_STREAMS_H
#define LIE_CUDA_SAMPLING_STREAMS_H
#include "lie/cuda_memory.h"
#include "lie/cuda_nucleus_flow.h"
#include "lie/sampling_groups.h"
#include "lie/choose_rows.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_SAMPLING_STREAMS_ABI 1u
typedef struct lie_cuda_sampling_streams lie_cuda_sampling_streams;
typedef enum {
    LIE_SAMPLE_STREAMS_IDLE,LIE_SAMPLE_STREAMS_NUCLEUS,
    LIE_SAMPLE_STREAMS_IDS,LIE_SAMPLE_STREAMS_VALUES,
    LIE_SAMPLE_STREAMS_READY,LIE_SAMPLE_STREAMS_FAILED
} lie_cuda_sampling_streams_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,max_stream_rows,max_rows,vocabulary;
    const lie_draft_sampling *sampling; /* Copied per physical slot. */
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_sampling_streams_options;
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint32_t slots,max_stream_rows,max_rows,vocabulary,groups,nucleus;
} lie_cuda_sampling_streams_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,streams,source_rows,single;
    lie_cuda_span logits,guard; /* Borrowed contiguous BF16 and uniform U32. */
    const int32_t *starts;
    const uint32_t *slots;
    const uint64_t *positions; /* Source-row-indexed absolute positions. */
} lie_cuda_sampling_streams_args;
typedef struct {const lie_cuda_sampling_streams *owner;uint64_t generation;} lie_cuda_sampling_streams_ticket;
typedef struct {
    lie_cuda_sampling_streams_phase phase;
    uint32_t streams,groups,nucleus_index,group_index,rows,needs_drain;
    uint64_t generation,frontiers,cohorts;
} lie_cuda_sampling_streams_status;
/* Admission queries actual device attributes and every reachable SDK row
 * shape, then allocates bounded PRIVATE device/pinned/HOST storage through
 * the shared memory owner. Sampling is immutable until close. Original
 * nucleus0..slots and all greedy/top-k/full groups are preserved. The existing
 * IDLE completion/queue is borrowed exclusively; NO new stream/event/thread.
 * Failures may return a poisoned closable owner. No model payload is read. */
lie_status lie_cuda_sampling_streams_create(lie_cuda_memory *,lie_cuda_completion *,const lie_cuda_sampling_streams_options *,lie_cuda_sampling_streams **,lie_error *);
lie_status lie_cuda_sampling_streams_sizes_get(lie_cuda_sampling_streams *,lie_cuda_sampling_streams_sizes *,lie_error *);
/* Copies all HOST frame metadata. Logits/guard remain immutable and borrowed
 * through take or checked abort. Validate EVERY group/nucleus frame and SDK
 * binding before any submission. Nucleus streams complete first in stream
 * order; ALL groups launch before any group readback. Each group's IDs read
 * and retire before its values, then original choose_rows per member. single1
 * requires one stream and preserves sample_rows's VALUES-before-IDs transfer
 * order instead; this is the original prompt-joining/single-engine rule. No hot
 * allocation/query/worker/wait, accepted State or client publication. */
lie_status lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *,const lie_cuda_sampling_streams_args *,lie_cuda_sampling_streams_ticket *,lie_error *);
lie_status lie_cuda_sampling_streams_observe(lie_cuda_sampling_streams *,lie_cuda_sampling_streams_ticket,uint32_t *,lie_error *);
/* Completed HOST physical picks in source-row order, gaps filled with -1.
 * Atomic copy after READY; stale/alias/size errors leave the output unchanged. */
lie_status lie_cuda_sampling_streams_take(lie_cuda_sampling_streams *,lie_cuda_sampling_streams_ticket,int32_t *,uint32_t,lie_error *);
lie_status lie_cuda_sampling_streams_snapshot(lie_cuda_sampling_streams *,lie_cuda_sampling_streams_status *,lie_error *);
int lie_cuda_sampling_streams_fd(const lie_cuda_sampling_streams *,unsigned);
/* Fault/cancellation only: checked drain of THIS queue. Retains all handles
 * on failed retirement. Close never destroys the borrowed completion/memory. */
lie_status lie_cuda_sampling_streams_abort(lie_cuda_sampling_streams *,lie_error *);
lie_status lie_cuda_sampling_streams_close(lie_cuda_sampling_streams **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
