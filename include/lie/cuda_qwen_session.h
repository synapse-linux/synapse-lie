/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SESSION_H
#define LIE_CUDA_QWEN_SESSION_H
#include "lie/cuda_qwen_graph.h"
#include "lie/cuda_completion.h"
#include "lie/qwen_ple_io.h"
#include "lie/cuda_sampling.h"
#include "lie/cuda_qwen_cycle.h"
#include "lie/qwen_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_session lie_cuda_qwen_session;
typedef enum { LIE_QWEN_SESSION_DECODE,LIE_QWEN_SESSION_PREFILL,LIE_QWEN_SESSION_PREFILL_STATE } lie_cuda_qwen_session_mode;
typedef struct {
    uint32_t capacity,max_rows,kv_bits,watchdog_ms;
    uint64_t device_budget_bytes,pinned_budget_bytes,host_budget_bytes;
} lie_cuda_qwen_session_options;
typedef struct { uint64_t device_bytes,pinned_bytes,host_bytes,own_host_bytes,own_pinned_bytes; } lie_cuda_qwen_session_sizes;
typedef enum { LIE_QWEN_SESSION_IDLE,LIE_QWEN_SESSION_RUNNABLE,LIE_QWEN_SESSION_WAIT_IO,LIE_QWEN_SESSION_WAIT_GPU,LIE_QWEN_SESSION_READY,LIE_QWEN_SESSION_FAILED } lie_cuda_qwen_session_phase;
typedef struct { const lie_cuda_qwen_session *owner;uint64_t generation; } lie_cuda_qwen_session_ticket;
typedef struct {
    lie_cuda_qwen_session_phase phase;lie_status outcome;
    uint64_t generation,read_source_bytes,read_staged_bytes;
    uint32_t position,rows,cancelled,pending_io,borrowed_io;
    lie_error error;
} lie_cuda_qwen_session_status;
/* Metadata-only, no CUDA call/payload read. Includes owned graph/state arenas,
 * pinned staging and all four owners' host metadata; excludes shared weights,
 * shared I/O queue/worker, CUDA/OS/allocator overhead and external consumers. */
lie_status lie_cuda_qwen_session_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session_sizes *,lie_error *);
/* Owns graph/state/completion/staging; pins this exact resident weight store.
 * Borrows a creator-owned shared I/O queue, which must outlive every session.
 * One queue worker serves all sessions; no session thread or per-step allocation.
 * Creator/current-device only. Partial failure retains a handle for close. */
lie_status lie_cuda_qwen_session_create(lie_cuda_qwen_weights *,lie_io *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session **,lie_error *);
/* Additive original C1 multi-decode owner. Same full GPU model/PLE/HC/attention/
 * MoE/head path, qualified prompt chain and shared reactor. Includes retained
 * cycle operands in all budgets. Whole decode acceptance is asynchronous:
 * resolve starts WAIT_GPU; advance retires its actual event to IDLE before
 * output publication/next forward. Old plan/create keep eager behavior. */
lie_status lie_cuda_qwen_session_cycle_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session_sizes *,lie_error *);
lie_status lie_cuda_qwen_session_cycle_create(lie_cuda_qwen_weights *,lie_io *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session **,lie_error *);
/* Original cycle with model-wide next-piece PLE futures. Session omits gather
 * scratch owned by the shared pipeline; includes current IDs/pinned staging.
 * Pipeline/model/direct/wake are borrowed through checked session close. */
lie_status lie_cuda_qwen_session_ahead_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session_sizes *,lie_error *);
lie_status lie_cuda_qwen_session_ahead_create(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_session **,lie_error *);
/* Explicit cache reserve carried through state and graph budgets. Logical
 * admission/history/public position and the shared reactive wake are unchanged.
 * Legacy ahead constructors select zero reserve. */
lie_status lie_cuda_qwen_session_ahead_plan_reserved(const lie_qwen_model_weights *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_session_sizes *,lie_error *);
lie_status lie_cuda_qwen_session_ahead_create_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_session **,lie_error *);
/* Original C1 AR path with dynamic cache and current-capacity graph binding.
 * Physical reserve and fixed workspace limits are unchanged. Whole-prompt
 * admission precedes every prompt piece; decode rows are one in this profile.
 * No session thread is added. Growth is request/round resource preparation;
 * native segment allocation/free can synchronize as in the original allocator. */
lie_status lie_cuda_qwen_session_ahead_dynamic_plan_reserved(const lie_qwen_model_weights *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_session_sizes *,lie_error *);
lie_status lie_cuda_qwen_session_ahead_dynamic_create_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_session **,lie_error *);
/* Same full original-profile session with graph/state/pending/sampling device
 * allocations and compute on the borrowed model-wide native pool/queue. */
lie_status lie_cuda_qwen_session_ahead_dynamic_create_shared_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t,lie_cuda_memory *,lie_cuda_qwen_session **,lie_error *);
/* Creator/device, IDLE empty session, once per request. Frozen depth6 profile
 * prepares min(physical limit,prompt_tokens+8), before any chunk/graph/I/O.
 * No accepted token/history/frontier mutation. Failure may retain partial
 * resource work for checked close. Each subsequent AR decode begin checks
 * min(physical limit,position+8); prompt-piece begin never grows the cache. */
lie_status lie_cuda_qwen_session_prepare_prompt(lie_cuda_qwen_session *,uint32_t prompt_tokens,uint32_t max_outputs,lie_error *);
lie_status lie_cuda_qwen_session_cache_snapshot(lie_cuda_qwen_session *,lie_cuda_qwen_cache_status *,lie_error *);
/* Retired dynamic IDLE slot only, after all window/logit/I/O consumers have
 * resolved. Retains graph, state, completion, pipeline and weight ownership;
 * resets accepted text state/history and shrinks cache as original _shrink.
 * Ticket generations and cache epochs are never reset. Failed/active slots
 * refuse reuse. No inference worker or extra wake is added. */
lie_status lie_cuda_qwen_session_recycle(lie_cuda_qwen_session *,lie_error *);
/* Copies physical token IDs, derives/schedules every sparse PLE read, attaches
 * the graph. All admission/queue-capacity refusals precede mutation. No wait.
 * Modes DECODE/PREFILL return last-row vocabulary logits (AR). PREFILL_STATE
 * updates candidate state without vocabulary projection/readback. It retains
 * device completion/status validation and explicit whole-window resolution.
 * A failed submission may retain live I/O/GPU loans; close must retire them. */
lie_status lie_cuda_qwen_session_begin(lie_cuda_qwen_session *,const int32_t *,uint32_t,uint32_t mode,lie_cuda_qwen_session_ticket *,lie_error *);
/* Same whole-window state/graph contracts. next IDs are known prompt input,
 * copied into exact predictive keys; never sampled/decode speculation. Calls
 * next-piece read-ahead before current staging, deriving history from accepted
 * raw history plus this piece. No wait, worker or accepted-history mutation. */
lie_status lie_cuda_qwen_session_begin_next(lie_cuda_qwen_session *,const int32_t *,uint32_t,uint32_t mode,const int32_t *next,uint32_t next_rows,lie_cuda_qwen_session_ticket *,lie_error *);
lie_status lie_cuda_qwen_session_admit(lie_cuda_qwen_session *,uint32_t next_piece,uint32_t *accepted,lie_error *);
/* One bounded graph stage or completion transition. The shared reactor drains
 * lie_io_fd BEFORE advancing every interested session, then waits on I/O plus
 * completion FDs of WAIT_GPU sessions when none is RUNNABLE. This call never drains shared I/O
 * notifications and never blocks for GPU/I/O. READY includes pinned host logits
 * only for outcome==OK and a logits-producing mode; failed/cancelled or
 * PREFILL_STATE windows have no publishable logits. */
lie_status lie_cuda_qwen_session_advance(lie_cuda_qwen_session *,lie_cuda_qwen_session_ticket,lie_error *);
int lie_cuda_qwen_session_fd(const lie_cuda_qwen_session *,unsigned kind);
lie_status lie_cuda_qwen_session_snapshot(lie_cuda_qwen_session *,lie_cuda_qwen_session_status *,lie_error *);
lie_status lie_cuda_qwen_session_cancel(lie_cuda_qwen_session *,lie_cuda_qwen_session_ticket,lie_error *);
/* Immutable BF16[vocab] host loan through resolve. No sampling/CPU forward. */
lie_status lie_cuda_qwen_session_logits(lie_cuda_qwen_session *,lie_cuda_qwen_session_ticket,const uint16_t **,uint32_t *,lie_error *);
/* Idle/zero-position only, copies settings. selected=0 retains full host logits
 * for valid configurations outside the device sampler's supported top-k range.
 * No new threads, allocation, forward, RNG advance or model mutation. */
lie_status lie_cuda_qwen_session_sampling(lie_cuda_qwen_session *,const lie_sampling *,uint32_t *,lie_error *);
/* READY sampled-token loan, immutable through resolve; device-sampling only.
 * Numerical failure/cancellation/no-head windows never expose a token. */
lie_status lie_cuda_qwen_session_token(lie_cuda_qwen_session *,lie_cuda_qwen_session_ticket,const int32_t **,lie_error *);
/* READY only. Explicit whole-window commit/discard, never token publication.
 * Cancellation/numerical failure can be discarded; I/O/CUDA failures poison
 * the session. Host logits must no longer have consumers before resolve. */
lie_status lie_cuda_qwen_session_resolve(lie_cuda_qwen_session *,lie_cuda_qwen_session_ticket,uint32_t accept,lie_error *);
/* IDLE/FAILED only. FAILED cleanup first takes its own finished I/O jobs; while
 * any remain active it returns INVALID with the handle retained. Then drains
 * GPU work before releasing loans, completion/graph/state and weights. A failed
 * release retains resources. Shared queue and weight store are never closed. */
lie_status lie_cuda_qwen_session_close(lie_cuda_qwen_session **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
