/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_REQUESTS_H
#define LIE_CUDA_QWEN_REQUESTS_H
#include "lie/cuda_qwen_collective.h"
#include "lie/stream.h"
#include "lie/cuda_logprob_capture.h"
#include "lie/cuda_grammar_mask.h"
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
    LIE_QREQUEST_PROMPT_SAMPLE,LIE_QREQUEST_PROMPT_CAPTURE,LIE_QREQUEST_PROMPT_DRAFT,LIE_QREQUEST_CAPTURE,LIE_QREQUEST_PROMPT_MASK} lie_cuda_qwen_request_phase;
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
 * As in the original generate preflight, logprobs and a structured grammar
 * cannot be bound to the same physical request.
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
/* Exclusive request admission. One constraint and mask owner per physical slot,
 * borrowed grammar/Stream retained through reset or checked close. Null grammar
 * unbinds (stream must be null). No binding means no mask allocation/operation.
 * Core owns the bounded CUDA storage on its existing queue/completion. The
 * external matcher/compiler storage is reported separately, never as exact fit.
 * Bind after Stream creation and before prefill; no live replacement. A slot
 * with a probability collector is refused by the original generate policy. */
lie_status lie_cuda_qwen_requests_grammar_bind(lie_cuda_qwen_collective *,uint32_t slot,lie_stream *,lie_grammar_constraint *,lie_error *);
/* Configure this model's exact serialized original TokenizerInfo once, before
 * its first structured reply. Copies the counted artifact within the same
 * finite C metadata budget; compiler construction remains lazy. No configure
 * means no compiler/tokenizer storage. The core reuses this model's compiler
 * and original bounded compiled-grammar cache across replies/resident trials.
 * Configured vocabulary must equal the checkpoint logits width. */
lie_status lie_cuda_qwen_requests_grammar_configure(lie_cuda_qwen_collective *,const lie_grammar_constraint_compiler_options *,lie_error *);
/* Original request refusal's model preflight. Reuses lazy model compiler and
 * cache; constructs no matcher, reply mask, Stream, CUDA work or worker. */
lie_status lie_cuda_qwen_requests_grammar_validate_spec(lie_cuda_qwen_collective *,const lie_grammar_spec *,lie_error *);
/* Create and bind a fresh core-owned reply constraint from that shared model
 * compiler. Spec is consumed synchronously. Reset/forget/checked close destroy
 * the constraint and mask, retaining the reusable model compiler. think_end=-1
 * means grammar active immediately; otherwise original delayed activation. */
lie_status lie_cuda_qwen_requests_grammar_create(lie_cuda_qwen_collective *,uint32_t slot,lie_stream *,
    const lie_grammar_spec *,int32_t think_end,lie_error *);
/* IDLE before decode forward. Runs original pending+draft Constraint.window,
 * prunes Stream proposals and returns the actual window used by collective.
 * Unbound streams retain the plain path. Matcher failure returns failed=1/OK,
 * marks ONLY this Stream/policy entry done and drops its held GDN operands;
 * caller accounts/finishes the slot and continues the surviving cohort.
 * A bound slot refuses a forward until this exact current window was prepared.
 * Output tokens are borrowed until its next prepare/advance/reset/close. */
lie_status lie_cuda_qwen_requests_window_prepare(lie_cuda_qwen_collective *,uint32_t slot,lie_stream *,
    lie_cuda_qwen_collective_window *,uint32_t *failed,lie_error *);
typedef struct {
    uint32_t bindings,owners,incomplete_owners,pending_masks,external_exact_bytes_known;
    uint64_t device_bytes,pinned_bytes,metadata_bytes,borrowed_grammar_metadata_bytes;
    uint64_t device_bytes_allocated,pinned_bytes_allocated;
    uint64_t calls,skipped,kernel_submissions,device_copy_submissions,host_frontiers,completed_masks;
    uint64_t compiled_grammar_estimated_bytes;
    uint64_t owned_grammar_metadata_bytes,compiler_metadata_bytes,tokenizer_info_bytes,compiler_cache_estimated_bytes;
    uint64_t peak_mask_device_bytes,peak_mask_pinned_bytes,peak_mask_metadata_bytes;
} lie_cuda_qwen_grammar_resources;
lie_status lie_cuda_qwen_requests_grammar_resources(lie_cuda_qwen_collective *,lie_cuda_qwen_grammar_resources *,lie_error *);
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
