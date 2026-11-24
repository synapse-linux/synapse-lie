/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_H
#define LIE_CORE_H
#include "lie/executor.h"
#include "lie/cache_ram.h"
#include "lie/mtp.h"
#include "lie/vision.h"
#include "lie/steering.h"
#include "lie/flow.h"
#include "lie/store.h"
#include "lie/prefill.h"
#include "lie/scheduler.h"
#include "lie/diagnostics.h"
#include "lie/token_loop.h"
#include "lie/throughput.h"
#include "lie/preparation.h"
#include "lie/prompt_budget.h"
#include "lie/expert_stream_plan.h"
#include <stdbool.h>
#include <stdint.h>

#define LIE_CORE_JOBS 8
#define LIE_OUTPUT_SLOTS 8
#define LIE_CORE_MAX_CONTEXT LIE_CONTEXT_LIMIT
#define LIE_CORE_MAX_OUTPUT LIE_CORE_MAX_CONTEXT
#define LIE_CORE_DEFAULT_OUTPUT 16384u
#define LIE_CORE_TOKEN_BYTES 256u
#define LIE_CORE_INPUT_BYTES (32u * 1024u * 1024u)
#define LIE_CORE_REQUEST_ABI 15u
#define LIE_SAMPLING_INHERIT_TEMPERATURE 1u
#define LIE_SAMPLING_INHERIT_TOP_K 2u
#define LIE_SAMPLING_INHERIT_TOP_P 4u
#define LIE_SAMPLING_INHERIT_ALL 7u
#define LIE_STOP_MAX 4u
#define LIE_STOP_BYTES 256u
#define LIE_PREFIX_CACHE_DEFAULT_BYTES LIE_CACHE_RAM_AUTO
typedef struct {
    uint64_t budget_bytes, retained_bytes, peak_retained_bytes;
    uint64_t index_bytes, index_budget_bytes;
    uint64_t lookups, hits, misses, reused_tokens, captures, evictions, skipped;
    uint64_t expanded_bytes, compression_attempts, compressed_captures;
    bool utility_policy, compression_enabled;
    unsigned entries;
    uint64_t requested_bytes, desired_bytes, largest_state_bytes;
    uint32_t observed_tokens, context_tokens;
    lie_cache_ram_status budget_status;
} lie_prefix_cache_info;
typedef enum { LIE_TOOLS_AUTO, LIE_TOOLS_NONE, LIE_TOOLS_REQUIRED, LIE_TOOLS_NAMED } lie_tool_choice;
typedef enum { LIE_INPUT_MESSAGES, LIE_INPUT_TOKENS, LIE_INPUT_TEXT } lie_input_kind;
/* Borrowed only for submit. Successful admission makes an independent bounded
 * copy; caller data can then be changed/freed. No protocol/parser ownership. */
typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_input_kind kind;
    lie_chat_template chat;
    const lie_image_input *images;
    size_t image_count;
    lie_tool_choice tool_choice;
    bool parallel_tool_calls;
    const char *named_tool;
    const int32_t *tokens;
    size_t token_count;
    const char *text;
    size_t text_bytes;
    unsigned
        max_tokens; /* Zero: min(remaining context, captured core generation
                     * policy), resolved after prompt preparation on the owner.
                     * Nonzero: exact caller budget, never silently capped. */
    lie_generation_options generation;
    lie_output_format format;
    const char *schema_json;
    bool strict;
    bool truncate_oldest; /* Preserve system messages and the latest user turn. */
    bool reasoning_history_set; /* Explicit chat history choice, including preserve. */
    const char *stop[LIE_STOP_MAX];
    size_t stop_count;
    lie_cache_metadata cache; /* Optional client-owned visible key / extension bytes. */
    lie_eos_policy eos_policy; /* Default STOP. IGNORE: raw text/tokens only,
                               * no stop strings or constrained output. */
    /* Only these omitted controls inherit the core policy at admission.
     * Zero preserves all explicit numeric values, including temperature zero.
     * request_init/direct token clients keep zero; protocol parsers mark absence. */
    uint32_t sampling_inherit;
} lie_core_request;
void lie_core_request_init(lie_core_request *);

typedef struct lie_core lie_core;
typedef struct lie_job lie_job;
typedef enum { LIE_LOADING, LIE_READY, LIE_FAILED, LIE_STOPPING, LIE_STOPPED } lie_core_state;
/* STOPPED means the owner has released all model/sequence handles and ended.
 * A close error remains visible even if the handle was released or a later
 * explicit retirement retry succeeds. Retained failures stay FAILED. */
typedef enum { LIE_EXECUTOR_IDLE, LIE_EXECUTOR_PREFILL, LIE_EXECUTOR_DECODE,
               LIE_EXECUTOR_CAPTURE, LIE_EXECUTOR_RESTORE } lie_executor_phase;
typedef enum { LIE_FINISH_NONE, LIE_FINISH_STOP, LIE_FINISH_LENGTH, LIE_FINISH_CANCEL,
               LIE_FINISH_INVALID, LIE_FINISH_BACKEND } lie_job_finish;
#define LIE_COMPLETION_ABI 2u
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint64_t job_id;
    lie_job_finish finish;
    uint32_t output_tokens, reasoning_tokens, pending_close_bytes;
    bool retired, thinking, reasoning_open, close_seen, has_answer, stop_string;
    bool answer_whitespace_only; /* Nonempty answer, exclusively ASCII whitespace. */
    int32_t terminal_token; /* -1: unavailable or no selected terminal ID. */
} lie_job_completion_info;
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint64_t retired_jobs;
    /* Natural stops only; tools count as answer bytes at this layer. */
    uint64_t empty_open, empty_closed, empty_no_reasoning;
    uint64_t stop_token_known, stop_token_unknown;
    uint64_t whitespace_only; /* Natural stop, nonempty ASCII-whitespace answer. */
    lie_job_completion_info last;
} lie_completion_info;
void lie_job_completion_info_init(lie_job_completion_info *);
void lie_completion_info_init(lie_completion_info *);
/* Shared authoritative observations, available after retirement without a
 * live provider. Latest job is bounded; counters include every retired job. */
lie_status lie_job_completion_snapshot(lie_job *, lie_job_completion_info *, lie_error *);
lie_status lie_core_completion_snapshot(lie_core *, lie_completion_info *, lie_error *);
/* Bounded latest-retirement observation. Match job_id before joining a
 * separately obtained completion snapshot; reads never run the tokenizer. */
lie_status lie_core_prompt_budget_snapshot(lie_core *, lie_prompt_budget_info *, lie_error *);
typedef struct {
    const char *model_path;
    const char *mtp_model_path; /* Optional sidecar; NULL with draft tokens uses model_path. */
    uint32_t mtp_draft_tokens; /* Nonzero enables embedded MTP without a sidecar. */
    const char *vision_model_path; /* Explicit encoder admission. */
    uint32_t context, chunk, max_active;
    lie_rope_profile rope_profile; /* Native default; explicit extended profile. */
    /* Idle device sessions and serialized prefix snapshots are separate tiers.
     * max_active bounds active plus retained live sessions. RAM is optional. */
    bool live_session_cache;
    uint64_t prefix_cache_bytes; /* AUTO by default; zero disables snapshots. */
    lie_cache_policy cache_policy;
    lie_store_options ssd; /* Explicit directory enables; zero defaults off. */
    lie_expert_stream_options expert_stream; /* Explicit opt-in, independent of prefix retention. */
} lie_core_options;
/* Live device-session retention and automatic RAM snapshot sizing are enabled
 * by default. Independent SSD persistence remains opt-in. */
void lie_core_options_init(lie_core_options *);
#define LIE_CORE_EXPERT_STREAM_INFO_ABI 2u
typedef struct {
    uint32_t abi_version,struct_bytes;
    bool requested,available,ram_available; /* Availability, not simulated metrics. */
    lie_expert_stream_options options;
    char owner[16],priority[64]; /* Core ownership and policy identity, not labels. */
    uint32_t priority_version,bundle_part_limit;
    /* Owner-published summaries at admission/call completion, not live GPU
     * counters or scrape-driven progress. All are unavailable when available0. */
    uint32_t cache_slots,pinned_slots;
    uint64_t cache_bytes,occupied_bytes,read_bytes,transfer_bytes,completed_loads,evictions;
    uint64_t calls_started[2],calls_finished[2],regions[2],windows[2];
} lie_core_expert_stream_info;
void lie_core_expert_stream_info_init(lie_core_expert_stream_info *);
/* Shared read-only configuration/capability view for server, bench and future
 * direct clients. No model/device/file call or cache progress from the reader.
 * available requires an admitted region-capable model.
 * No model-family or HIP/CUDA type is exposed by this API. */
lie_status lie_core_expert_stream_snapshot(lie_core *,lie_core_expert_stream_info *,lie_error *);
typedef enum {
    LIE_CORE_OPTIONS_OK,
    LIE_CORE_OPTIONS_LIMITS,
    LIE_CORE_OPTIONS_MODEL,
    LIE_CORE_OPTIONS_STORAGE,
    LIE_CORE_OPTIONS_MTP,
    LIE_CORE_OPTIONS_VISION,
    LIE_CORE_OPTIONS_CACHE_POLICY,
    LIE_CORE_OPTIONS_EXPERT_STREAM
} lie_core_options_problem;
/* Shared startup gate for the server, native bench and core constructor.
 * Management-only servers may omit a model; dependent features still require
 * one. This does not inspect files or admit model-specific capabilities. */
lie_core_options_problem lie_core_options_check(const lie_core_options *,
                                                const lie_prefill_options *,
                                                bool model_optional);
#define LIE_GENERATION_POLICY_ABI 10u
typedef struct {
  uint32_t abi_version, struct_bytes, max_output_tokens;
  lie_reasoning_options reasoning;
    lie_penalty_options penalties;
    double frequency_penalty, presence_penalty;
    double temperature, top_p;
    int32_t top_k;
    bool require_reasoning_answer; /* Plain thinking chat only. */
    bool require_reasoning_object; /* Stronger policy for the same eligible requests. */
    uint32_t reasoning_answer_reserve; /* Slots after the forced close for thinking chat
                                       * with no explicit request budget. Zero disables. */
    bool close_repeated_reasoning_object; /* Opt-in plain thinking chat with an object answer. */
    bool recover_reasoning_draft_eos; /* Resume a sampled stop after a complete hidden object. */
    bool recover_reasoning_eos; /* Resume after nonempty open reasoning, including plain prose. */
} lie_generation_policy;
void lie_generation_policy_init(lie_generation_policy *);
/* Resolve a chat request against its captured policy before prompt sizing.
 * budget_inherited may be NULL. A nonzero result budget can still be clipped
 * to the available output space when inherited. */
lie_reasoning_options lie_core_resolve_reasoning(const lie_core_request *,
                                                 const lie_generation_policy *,
                                                 bool *budget_inherited);
/* Captured for subsequently admitted jobs, including queued jobs. No provider
 * work, allocation or added thread. Explicit request limits exceeding policy
 * are refused; AUTO is bounded again after actual prompt preparation. */
lie_status lie_core_set_generation_policy(lie_core *,
                                          const lie_generation_policy *,
                                          lie_error *);
lie_status lie_core_generation_policy_snapshot(lie_core *,
                                               lie_generation_policy *,
                                               lie_error *);
typedef struct {
    lie_core_state state;
    unsigned queued, active, output_blocked;
    lie_executor_phase executor_phase;
    uint64_t prefill_started, prefill_returned, decode_started, decode_returned;
    uint64_t decode_batches, decode_batch_rows, decode_single_calls;
    uint64_t cancel_during_prefill, cancel_during_decode;
    /* Completed model output, not client delivery. */
    uint64_t generated_tokens, completed_requests, cancelled_requests, failed_requests;
    uint64_t
        generated_reasoning_tokens; /* Subset of confirmed generated_tokens. */
    uint64_t output_validation_errors; /* Semantic output; executor counts stay physical. */
    uint64_t reasoning_only_stops, length_in_reasoning, length_in_answer;
    uint64_t forced_reasoning_tokens; /* Complete forced sequence, within output
                                      * totals; post-close suffix is answer. */
    uint64_t mtp_drafted, mtp_accepted;
    lie_prefix_cache_info cache;
    lie_cache_policy cache_policy;
    lie_store_info ssd;
    lie_model_info model;
    lie_rope_profile rope_profile;
    lie_mtp_info mtp;
    lie_vision_info vision;
    char error[256];
} lie_core_info;
typedef struct {
    unsigned prompt_tokens, output_tokens;
    unsigned reasoning_tokens;   /* Subset of confirmed output, including the
                                    close-marker token. */
    unsigned output_token_limit; /* Zero before preparation; then the resolved
                                 * exact generation budget, including auto. */
    unsigned reasoning_token_limit, forced_reasoning_tokens;
    lie_job_finish finish;
    bool prepared, retired;
    bool semantic_checked, output_invalid;
    unsigned tool_calls;
    /* Completed executor-call wall durations, or per-job preparation-through-
     * prefill elapsed time selected by prefill_timing_scope. Shared batch and
     * prepared-job times overlap across jobs; never sum them for core rates.
     * Queue-before-admission/flow/client waits are excluded. Not GPU-only. */
    bool timing_valid;
    /* Admission to first worker step; independent of executor PP/TG timing. */
    bool queue_timing_valid;
    uint64_t queue_ns;
    unsigned prefill_tokens, prefill_calls, decode_calls;
    uint32_t max_decode_output_tokens; /* Admitted completed burst, AR = 1. */
    uint64_t mtp_drafted, mtp_accepted;
    uint64_t prefill_ns, decode_ns;
    unsigned cached_tokens;
    uint64_t cache_capture_ns, cache_restore_ns;
    unsigned live_cached_tokens; /* Resident GPU prefix, no snapshot upload. */
    unsigned ssd_cached_tokens;
    uint64_t ssd_read_ns; /* File read/validation, excludes owner GPU upload. */
    /* Explicit temporary prompt checkpoints, independent of cache quotas.
     * Replay is real prefill work, excluded only from the new-suffix PP timer.
     * Client latency and core physical-work counters still include it. */
    unsigned checkpoint_replayed_tokens, checkpoint_replay_calls;
    uint64_t checkpoint_replay_ns, checkpoint_capture_ns, checkpoint_restore_ns;
    uint64_t checkpoint_payload_bytes;
    uint64_t checkpoint_prefill_ns, checkpoint_decode_ns; /* Whole owner phase,
        * including orchestration/readiness; excludes checkpoint I/O/replay. */
    char error[256];
    uint32_t prefill_timing_scope; /* lie_timing_scope; phases include preparation wait. */
} lie_job_info;

/* One device owner; cancellation is a lifetime-protected cross-thread latch.
 * Request/metadata APIs never call the numerical provider on client threads. */
lie_core *lie_core_create(const lie_core_options *);
/* Explicit initial model-wide directions. Both option structures and the path
 * are copied before return; admission/load runs on the existing device owner.
 * NULL preserves lie_core_create's exact absent-bank provider path. Existing
 * unversioned options/info layouts and request ABI are unchanged. */
lie_core *lie_core_create_steered(const lie_core_options *,
                                  const lie_steering_model_options *);
/* Additive capacity admission; NULL prefill preserves the initial chunk's
 * existing scratch reservation. Both option structures are copied before
 * return. Existing options/info/request layouts remain unchanged. */
lie_core *lie_core_create_prefill(const lie_core_options *,
                                 const lie_prefill_options *,
                                 const lie_steering_model_options *);
/* READY-only, nonblocking configuration change for subsequently admitted
 * jobs. Existing/queued jobs retain their captured chunk and cache identity.
 * Values must be 1..LIE_PREFILL_MAX_CHUNK and fit the reserved capacity.
 * No worker, allocation, model reload or provider call is added. */
lie_status lie_core_set_prefill_chunk(lie_core *, uint32_t tokens, lie_error *);
/* Additive scheduling/trace inspection, independent of HTTP. A mode change is
 * copied at the next owner turn; it cannot preempt a running call. Trace storage
 * is a fixed preallocated ring, disabled by default. Overflow counts dropped
 * records; it never blocks inference. Existing request/info layouts unchanged. */
lie_status lie_core_set_schedule_mode(lie_core *, lie_schedule_mode, lie_error *);
lie_status lie_core_schedule_snapshot(lie_core *, lie_schedule_info *, lie_error *);
/* Phase counters and rates use the same monotonic source and explicit scopes.
 * Prepared-phase cohorts include I/O; serial call diagnostics stay separate.
 * Copied under the core gate, in any state; invalid tags preserve output.
 * Does not reset intervals, synchronize devices or sum overlapping job timers. */
lie_status lie_core_throughput_snapshot(lie_core *, lie_throughput_info *, lie_error *);
/* Immutable owner-published row preparation counters; no executor call on the
 * reader's thread. available=false when the provider exposes no accounting. */
lie_status lie_core_preparation_snapshot(lie_core *, lie_preparation_info *, lie_error *);
lie_status lie_core_trace_enable(lie_core *, bool, lie_error *);
/* Disabled by default; change only with no admitted/preparing jobs. Totals
 * retain earlier enabled intervals. Snapshots never enable/reset diagnostics. */
lie_status lie_core_diagnostics_enable(lie_core *, bool, lie_error *);
lie_status lie_core_diagnostics_snapshot(lie_core *, lie_diagnostics_info *, lie_error *);
/* Admission-copied loop policy. Default REPORT observes exact output IDs only;
 * STOP explicitly cancels that job after its completed decode burst, preserving
 * physical usage and normal cancellation semantics. CLOSE_REASONING accepts
 * the complete model-declared close after a committed reasoning loop if the
 * output budget leaves room for an answer token. OFF performs no token scan.
 * Snapshots use existing metadata gates and make no provider calls. Existing
 * request/options/info layouts and ABI remain unchanged. */
lie_status lie_core_set_loop_policy(lie_core *, const lie_loop_options *, lie_error *);
lie_status lie_core_loop_snapshot(lie_core *, lie_loop_info *, lie_error *);
lie_status lie_job_loop_snapshot(lie_job *, lie_loop_report *, lie_error *);
/* 1 copied event, 0 empty, -1 invalid destination; no provider call/wait. */
int lie_core_trace_next(lie_core *, lie_schedule_event *);
/* Copied under the core gate in any state. Tagged output required; refusal
 * leaves it unchanged. Capacity is a reserved upper bound; actual calls are
 * also bounded by context and the provider's advertised capacity. */
lie_status lie_core_prefill_snapshot(lie_core *, lie_prefill_info *, lie_error *);
/* Immutable admission choice, available while the caller holds a job pin. */
lie_status lie_job_prefill_snapshot(lie_job *, lie_prefill_info *, lie_error *);
/* READY-only admission record copied under the core gate; never a provider
 * call on the client. Tagged output required; refusal leaves it unchanged.
 * Host vector bytes and provider-reported device vector bytes are separate
 * from model weights/KV and do not include allocation overhead/workspaces. */
lie_status lie_core_steering_snapshot(lie_core *, lie_steering_model_info *, lie_error *);
/* Copied last completed owner observation; callable from clients in any state.
 * No numerical provider call, lock overlap, thread or device synchronization.
 * Tagged output required; unavailable observations never imply zero GPU work. */
lie_status lie_core_attention_dispatch_snapshot(lie_core *,
  lie_attention_dispatch_info *, lie_error *);
/* Copy of the provider's model-load selection, never a client-thread provider
 * call. Unsupported providers return a tagged supported=false snapshot. */
lie_status lie_core_kernel_plan_snapshot(lie_core *,lie_kernel_plan_info *,lie_error *);
#define LIE_JOB_STEERING_ABI 1u
typedef struct {
    uint32_t abi_version, struct_bytes;
    bool policy_ready, pending;
    uint64_t submitted, completed, applied_position;
    lie_status status; /* Latest completed change; pending is separate. */
    lie_steering_settings requested;
    lie_steering_policy_info policy; /* Last owner-confirmed retained frontier. */
    unsigned char semantic_scope[32], combined_scope[32];
    char error[256];
} lie_job_steering_info;
/* One pending copied change per job; no provider call, wait or added thread.
 * Ticket output stays unchanged on refusal. Success means admission only:
 * observe completed==ticket and status in the snapshot. The existing owner
 * applies at a scheduling boundary; an already selected call can finish first.
 * applied_position names the retained boundary, never a promised output index.
 * Latest completion is retained until the next completion, including retirement.
 * Caller must hold a live job pin; scales require a model-admitted bank. */
lie_status lie_job_change_steering(lie_job *, const lie_steering_settings *,
                                  uint64_t *ticket, lie_error *);
lie_status lie_job_steering_snapshot(lie_job *, lie_job_steering_info *, lie_error *);
#define LIE_STEERING_SCHEDULE_ABI 1u
#define LIE_STEERING_SCHEDULE_MAX 64u
typedef struct {
    uint64_t position; /* Retained physical frontier, including prompt positions. */
    lie_steering_settings settings;
} lie_steering_step;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t count;
    const lie_steering_step *steps;
} lie_steering_schedule;
typedef struct {
    bool attempted, applied;
    lie_status status;
    uint64_t actual_position;
} lie_steering_step_result;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t count, completed, applied;
    bool terminal;
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX];
    lie_steering_step_result results[LIE_STEERING_SCHEDULE_MAX];
} lie_steering_schedule_info;
/* Admission copies 1..64 strictly increasing steps before job publication.
 * Position zero changes the initial session policy before cache lookup; later
 * boundaries split prefill and limit each row's retained AR/MTP burst. Existing
 * logits/tensors remain unchanged. Cache reuse cannot cross an unapplied step.
 * Positions must fit the prepared prompt plus output budget; natural EOS can
 * retire before a step, which remains unapplied/Cancelled in the final snapshot.
 * Live unscheduled changes are refused for planned jobs to preserve identity.
 * NULL schedule preserves lie_core_submit. Return codes are those of submit. */
int lie_core_submit_steering(lie_core *, const lie_core_request *,
                              const lie_steering_schedule *, lie_job **out);
/* Tagged snapshot, unchanged on refusal. No plan reports count zero. */
lie_status lie_job_steering_schedule_snapshot(lie_job *,
                                             lie_steering_schedule_info *, lie_error *);
void lie_core_stop(lie_core *);
/* Additive, thread-safe retirement observation and retry. A blocked owner has
 * stopped inference but retains failed sequence/model handles on its original
 * thread. Retry only schedules one owner-side release attempt; it does not
 * replay inference or clear the original error. STOPPED is still required for
 * destruction. Clients may exit nonzero on blocked rather than wait forever. */
#define LIE_CORE_RETIREMENT_ABI 1u
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t retained_sequences;
    bool model_retained, blocked;
    uint64_t attempts;
} lie_core_retirement_info;
void lie_core_retirement_info_init(lie_core_retirement_info *);
/* Tagged output required; unchanged on refusal. */
lie_status lie_core_retirement_snapshot(lie_core *, lie_core_retirement_info *, lie_error *);
lie_status lie_core_retirement_retry(lie_core *, lie_error *);
/* STOPPED and all consumer job references released are required. */
void lie_core_destroy(lie_core *);
void lie_core_snapshot(lie_core *, lie_core_info *);
int lie_core_fd(lie_core *);
void lie_core_drain(lie_core *);
/* 0 success, 1 not ready, 2 queue full, 3 invalid input/allocation failure.
 * Input remains caller-owned on every outcome. Queued+active bounded to eight. */
int lie_core_submit(lie_core *, const lie_core_request *, lie_job **out);
lie_flow *lie_job_flow(lie_job *);
void lie_job_snapshot(lie_job *, lie_job_info *);
void lie_job_cancel(lie_job *);
/* Independent owned metadata copy; caller clears it with lie_cache_metadata_clear. */
bool lie_job_cache_metadata(lie_job *,lie_cache_metadata *);
/* Stable snapshots copied while holding metadata ownership. Prompt requires
 * prepared=true; output IDs are validated model output, not delivery receipts.
 * BUFFER_SMALL reports required count; no partial copy or provider call. */
lie_status lie_job_prompt_tokens(lie_job *, int32_t *, size_t, size_t *);
lie_status lie_job_output_tokens(lie_job *, int32_t *, size_t, size_t *);
/* Completed target logit witnesses. Opt-in: ordinary requests do not copy
 * logits or change their speculative dispatch width. */
lie_status lie_job_logprobs(lie_job *, size_t offset, lie_token_logprobs *,
                            size_t capacity, size_t *required);
/* Release any output loan first. In-flight work retains the core job. */
void lie_job_release(lie_job *);
lie_status lie_job_logprob(lie_job *,size_t index,lie_token_logprobs *);
void lie_job_retain(lie_job *); /* Caller already owns a live reference. */
size_t lie_job_retention_bytes(lie_job *); /* Conservative, excludes model/KV cache. */
/* Immutable admission-time output reservation, including AUTO policy/context
 * resolution. Available before preparation; the final prompt may lower the
 * actual output_token_limit. Later policy changes cannot change this bound. */
unsigned lie_job_output_capacity(lie_job *);
#endif
