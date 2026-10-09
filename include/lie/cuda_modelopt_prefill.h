/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_PREFILL_H
#define LIE_CUDA_MODELOPT_PREFILL_H
#include "lie/cuda_modelopt_resources.h"
#include "lie/cuda_modelopt_flow.h"
#include "lie/cuda_sampling_streams.h"
#include "lie/cuda_modelopt_reply.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_PREFILL_ABI 3u
typedef struct lie_cuda_modelopt_prefill lie_cuda_modelopt_prefill;
typedef enum {
    LIE_MODELOPT_PREFILL_IDLE,LIE_MODELOPT_PREFILL_WINDOW,
    LIE_MODELOPT_PREFILL_MASK,LIE_MODELOPT_PREFILL_SAMPLE,
    LIE_MODELOPT_PREFILL_CAPTURE,LIE_MODELOPT_PREFILL_DONE,
    LIE_MODELOPT_PREFILL_FAILED
} lie_cuda_modelopt_prefill_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_draft_sampling sampling;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
    uint64_t kept_device_budget_bytes; /* 0 disables kept prompt snapshots */
} lie_cuda_modelopt_prefill_options;
typedef struct {
    lie_cuda_modelopt_prefill_phase phase;
    uint32_t total,committed,first,failed;
} lie_cuda_modelopt_prefill_state;
typedef struct {
    uint32_t valid,position,history_rows;
    uint64_t device_bytes;
} lie_cuda_modelopt_prefill_kept_state;
/* Called after the stopped chunk has completed, before its snapshot storage
 * can be reused. A consumer that retains the point calls
 * lie_cuda_modelopt_kept_clone_enqueue on stream before returning. The
 * callback must not reenter this prefill owner. */
typedef lie_status (*lie_cuda_modelopt_prefill_keep_fn)(uint32_t position,
    const lie_cuda_modelopt_kept_point *point,void *stream,void *context,
    lie_error *);
/* Serial text prompt from a fresh State, chunked at the admitted prompt-row
 * width. The caller retains unchanged prompt tokens through DONE. Full-chunk commit,
 * next-chunk n-gram read-ahead and final-row sample follow the original
 * TensorFold order on the same CUDA queue. The begin_reply variant binds
 * prepared grammar/probability owners. MTP and image rows remain separate. */
lie_status lie_cuda_modelopt_prefill_create(lie_cuda_modelopt_resources *,
    lie_cuda_memory *,lie_cuda_completion *,lie_qwen_ple_pipeline *,
    const lie_cuda_modelopt_prefill_options *,lie_cuda_modelopt_prefill **,lie_error *);
/* Rebuilds only when the idle sampler profile changes. On a rebuild failure
 * the owner is poisoned and can only be closed. */
lie_status lie_cuda_modelopt_prefill_set_sampling(lie_cuda_modelopt_prefill *,
    const lie_draft_sampling *,lie_error *);
lie_status lie_cuda_modelopt_prefill_begin(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,lie_error *);
/* Optional request controls are borrowed through DONE in each _reply variant.
 * The caller keeps them alive and handles their abort on failure; serial
 * requests retain them. Only the final sampled row is masked/captured,
 * including after kept-point or same-State resume paths. */
lie_status lie_cuda_modelopt_prefill_begin_reply(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,
    const lie_cuda_modelopt_reply *,lie_error *);
/* keep_at is a token count in [1,count]. The retained snapshot becomes valid
 * after the containing chunk's completion and is visible only after DONE.
 * A later fresh prompt requires explicit kept_discard first. */
lie_status lie_cuda_modelopt_prefill_begin_kept(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,lie_error *);
lie_status lie_cuda_modelopt_prefill_begin_kept_reply(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const lie_cuda_modelopt_reply *,lie_error *);
/* TensorFold stop schedule: stops strictly inside the prompt are deduplicated
 * by value, keep_at may be inside a stopped chunk, and each completed point is
 * delivered once when keep is supplied. The caller retains unchanged stops and tokens
 * until DONE. The callback must enqueue any durable device copy on the
 * supplied queue before returning.
 * The optional keep_at snapshot remains owned by the prefill object. */
lie_status lie_cuda_modelopt_prefill_begin_stops(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,lie_error *);
lie_status lie_cuda_modelopt_prefill_begin_stops_reply(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,
    const lie_cuda_modelopt_reply *,lie_error *);
/* Resume the retained text-only point in the same State. Prefix attention
 * cache rows must still be resident and prefix tokens must match exactly;
 * only suffix tokens [position,count) are computed. The kept point remains
 * available for another branch. */
lie_status lie_cuda_modelopt_prefill_begin_resume(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,lie_error *);
lie_status lie_cuda_modelopt_prefill_begin_resume_reply(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,
    const lie_cuda_modelopt_reply *,lie_error *);
/* Resume the stable point and deliver later prompt stops through the separate
 * scratch snapshot. The retained point remains available for another branch. */
lie_status lie_cuda_modelopt_prefill_begin_resume_stops(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,lie_error *);
lie_status lie_cuda_modelopt_prefill_begin_resume_stops_reply(lie_cuda_modelopt_prefill *,
    const int32_t *tokens,uint32_t count,const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,
    const lie_cuda_modelopt_reply *,lie_error *);
lie_status lie_cuda_modelopt_prefill_advance(lie_cuda_modelopt_prefill *,
    uint32_t *ready,lie_error *);
lie_status lie_cuda_modelopt_prefill_first(lie_cuda_modelopt_prefill *,
    int32_t *token,lie_error *);
lie_status lie_cuda_modelopt_prefill_release(lie_cuda_modelopt_prefill *,lie_error *);
lie_status lie_cuda_modelopt_prefill_snapshot(lie_cuda_modelopt_prefill *,
    lie_cuda_modelopt_prefill_state *,lie_error *);
lie_status lie_cuda_modelopt_prefill_kept_snapshot(lie_cuda_modelopt_prefill *,
    lie_cuda_modelopt_prefill_kept_state *,lie_error *);
lie_status lie_cuda_modelopt_prefill_kept_discard(lie_cuda_modelopt_prefill *,lie_error *);
lie_status lie_cuda_modelopt_prefill_close(lie_cuda_modelopt_prefill **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
