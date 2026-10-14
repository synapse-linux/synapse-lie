/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_CAPTURE_H
#define LIE_CUDA_LOGPROB_CAPTURE_H
#include "lie/cuda_completion.h"
#include "lie/cuda_logprob_lse.h"
#include "lie/probabilities.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LOGPROB_CAPTURE_ABI 1u
typedef struct lie_cuda_logprob_capture lie_cuda_logprob_capture;
typedef struct {
    uint32_t abi_version,struct_bytes,columns,top,max_tokens,max_source_rows;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_logprob_capture_options;
typedef enum {LIE_LCAP_IDLE,LIE_LCAP_CHOSEN,LIE_LCAP_SCORES,LIE_LCAP_IDS,LIE_LCAP_READY,LIE_LCAP_FAILED} lie_cuda_logprob_capture_phase;
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint32_t columns,top,top_count,maximum_batch,maximum_tokens,maximum_source_rows;
} lie_cuda_logprob_capture_sizes;
typedef struct {
    lie_cuda_logprob_capture_phase phase;
    uint32_t accepted,completed,current_batch,holds,collector_retained;
    uint64_t captures,chunks,host_frontiers;
} lie_cuda_logprob_capture_status;
/* Concrete C17 original cuda.logprobs.capture. Startup queries every admitted
 * row-count profile for original typed-I64 top-k/sort; numerical work remains
 * original kernels/worklets. Uses the EXISTING shared allocator queue and
 * completion: no additional event/worker/queue, runtime Python/ATen or CPU
 * logits/reduction. Exact original128MiB batching, three SEPARATE HOST frontiers
 * (chosen, scores, IDs), and collector.add after the completed frontier(s).
 * All allocations are startup-budgeted. Fixed admitted top permits sharing
 * one owner across collectors with that top; different tops need independently
 * prepared owners. Immutable original LSE descriptor must outlive close.
 * Selected rows retain original SmallIndex<=16 when32-bit element indexing
 * permits, otherwise original vectorized16/general first-dimension gather.
 * Split64-bit TensorIterator byte-offset cases still REFUSE. SDK profile
 * metadata is bounded by the actual original chunk, with no16-row cap. */
lie_status lie_cuda_logprob_capture_create(lie_cuda_memory *,lie_cuda_completion *,const lie_cuda_logprob_capture_options *,
    const lie_cuda_logprob_lse_bundle *,lie_cuda_logprob_capture **,lie_error *);
lie_status lie_cuda_logprob_capture_sizes_get(lie_cuda_logprob_capture *,lie_cuda_logprob_capture_sizes *,lie_error *);
lie_status lie_cuda_logprob_capture_binding(lie_cuda_logprob_capture *,lie_cuda_memory *,lie_cuda_completion *,uint32_t vocabulary,
    uint32_t tokens,uint32_t source_rows,lie_probabilities *,lie_error *);
/* Begin copies bounded HOST tokens/positions/optional I64 source indices into
 * private metadata, then submits only the first original chosen frontier.
 * Null row_indices means direct contiguous source with source_rows==tokens.
 * Nonnull indices perform original DEVICE index_select on the FULL source even
 * when indices form a contiguous prefix. Source/guard stay immutable through
 * take/checked abort; source must pass the producing model's fault frontier.
 * Collector is retained through take/abort. Partial add effects survive faults.
 * No hot allocation/query, synchronous wait or accepted-State publication. */
lie_status lie_cuda_logprob_capture_begin(lie_cuda_logprob_capture *,lie_cuda_span logits,uint32_t source_rows,
    const int32_t *tokens,const uint64_t *positions,const int64_t *row_indices,uint32_t count,
    lie_cuda_span guard,lie_probabilities *,lie_error *);
lie_status lie_cuda_logprob_capture_observe(lie_cuda_logprob_capture *,uint32_t *ready,lie_error *);
/* READY only; completed collector rows already exist. Release retained source/
 * collector and return to IDLE. This is not model State commit/token emission. */
lie_status lie_cuda_logprob_capture_take(lie_cuda_logprob_capture *,lie_error *);
lie_status lie_cuda_logprob_capture_snapshot(lie_cuda_logprob_capture *,lie_cuda_logprob_capture_status *,lie_error *);
/* Registered inference bindings retain this owner until all request loans
 * retire; close refuses such holds. No implicit engine/client ownership. */
lie_status lie_cuda_logprob_capture_hold(lie_cuda_logprob_capture *,lie_error *);
lie_status lie_cuda_logprob_capture_release(lie_cuda_logprob_capture *,lie_error *);
/* Shutdown/failure only: drain THIS queue, retire only the owned ticket, retain
 * resources on failure. Successful abort poisons owner; no reset/retry/rollback
 * of already added rows. No foreign queue or completion is retired. */
lie_status lie_cuda_logprob_capture_abort(lie_cuda_logprob_capture *,lie_error *);
lie_status lie_cuda_logprob_capture_close(lie_cuda_logprob_capture **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
