/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_REQUESTS_H
#define LIE_CUDA_QWEN_REQUESTS_H
#include "lie/cuda_qwen_collective.h"
#include "lie/stream.h"
#include "lie/cuda_logprob_capture.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef lie_status (*lie_qwen_capture)(void *,lie_cuda_span,const int32_t *,const uint64_t *,uint32_t,lie_error *);
typedef lie_status (*lie_qwen_advance)(void *,const int32_t *,uint32_t,lie_error *);
/* Same-queue grammar mask before sampling. Output is a borrowed DEVICE row;
 * the provider keeps it immutable through checked sampling and capture. */
typedef lie_status (*lie_qwen_mask)(void *,lie_cuda_span,uint64_t,lie_cuda_span *,lie_error *);
typedef struct {
    uint32_t slot;
    lie_stream *stream;
    lie_qwen_capture capture;
    lie_qwen_advance advance;
    void *user;
    uint32_t copy_count;
    const int32_t *copy_tokens;
} lie_cuda_qwen_request;
typedef enum {LIE_QREQUEST_IDLE,LIE_QREQUEST_COMMIT,LIE_QREQUEST_DRAFT,LIE_QREQUEST_EMIT,LIE_QREQUEST_DONE,LIE_QREQUEST_FAILED,
    LIE_QREQUEST_PROMPT_SAMPLE,LIE_QREQUEST_PROMPT_CAPTURE,LIE_QREQUEST_PROMPT_DRAFT,LIE_QREQUEST_CAPTURE} lie_cuda_qwen_request_phase;
typedef struct {lie_cuda_qwen_request request;lie_qwen_mask mask;} lie_cuda_qwen_prompt_request;
typedef struct {lie_cuda_qwen_request_phase phase;uint32_t streams,done_mask,error_mask,draft_streams;uint64_t round;} lie_cuda_qwen_request_status;
/* Original MultiDecoder.copy configuration, default0. Exclusive startup before
 * warmup/first request; no environment read or allocation in the engine. Every
 * drafting Stream must prepare its min_match8 shared index before admission
 * timing/prefill; AR Streams have none. Warmup follows this same configuration.
 * Existing request/Stream option layouts are unchanged. */
lie_status lie_cuda_qwen_requests_copy_configure(lie_cuda_qwen_collective *,uint32_t enabled,lie_error *);
/* Admission-only original Probabilities binding on an unused physical slot
 * or an admitted filling request before its first new prompt row executes.
 * Null collector unbinds. Core owns prepared capture profiles, shared by equal
 * top values; collector/bundle remain borrowed and retained. All profile bytes
 * count against the collective's SAME finite budgets. No HTTP/bench policy,
 * hidden event/worker or runtime Python. Bind before Stream admission/prefill;
 * reset/forget unbind completed slots before another collector is attached.
 * A bound concrete collector cannot coexist with legacy request.capture.
 * No collector means no capture owner/module/device allocation by default. */
lie_status lie_cuda_qwen_requests_probabilities_bind(lie_cuda_qwen_collective *,uint32_t slot,lie_probabilities *,
    const lie_cuda_logprob_lse_bundle *,lie_error *);
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes,borrowed_collector_metadata_bytes;
    uint64_t captures,chunks,host_frontiers;
    uint32_t profiles,incomplete_profiles,bindings,active;
} lie_cuda_qwen_logprob_resources;
lie_status lie_cuda_qwen_requests_logprob_resources(lie_cuda_qwen_collective *,lie_cuda_qwen_logprob_resources *,lie_error *);
/* SAMPLED decode cohort only. Validate/copy bindings in original segment
 * order, retain each stream, plan original acceptance, capture chosen logits
 * BEFORE commit, then submit the existing partial State commit. Streams,
 * callback contexts and optional copy continuations survive DONE/checked close.
 * Owned CopyIndex proposals run after the first MTP compute submission and
 * length update, before head row selection; explicit copies cannot coexist
 * with an owned index. No initial serial prompt copy query is introduced.
 * No new allocation/query/completion/queue/worker. Capture is an optional
 * same-queue C provider; no HOST wait or client token emission in begin. */
lie_status lie_cuda_qwen_requests_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_request *,uint32_t,double confidence,lie_error *);
/* Checked committed IDLE, before bulk sample_join_begin. Ending order must
 * match selected prompt segments. Unstarted streams are retained, then each
 * first row is masked/sampled/captured/advanced, started and emitted BEFORE
 * its initial serial MTP chain. The next prompt is sampled only after that
 * chain retires. Drafting needs initial_draft_prepare, which admits distinct
 * positive-confidence and confidence0 mapped producers. AR requests need none.
 * Caller step supplies monotonic time; no HTTP policy, worker or new event. */
lie_status lie_cuda_qwen_prompts_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_prompt_request *,uint32_t,double confidence,lie_error *);
/* Nonblocking existing commit/draft completion. On checked commit: append
 * original committed input prefix, count verified window, advance grammar;
 * draft ALL eligible streams before Stream.take emits ANY new tokens. Actual
 * original packet producer and MTP forward drive chaining on the same queue.
 * now_ns is supplied by the client's monotonic clock, not an engine wait.
 * Prompt _joined/initial-draft orchestration remains a separate source path. */
lie_status lie_cuda_qwen_requests_step(lie_cuda_qwen_collective *,uint64_t now_ns,uint32_t *ready,lie_error *);
lie_status lie_cuda_qwen_requests_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_request_status *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
