/* SPDX-License-Identifier: MIT */
#ifndef LIE_WORKER_INTERNAL_H
#define LIE_WORKER_INTERNAL_H

/* Private owner state shared by the worker and its direct C17 modules. */
#include "core_events.h"
#include "core_input.h"
#include "reasoning_draft.h"
#include "generation.h"
#include "lie/core.h"
#include "lie/core_checkpoint.h"
#include "lie/core_sampling_observer.h"
#include "lie/preparation.h"
#include "lie/reasoning.h"
#include "prefix_cache.h"
#include "scheduler.h"
#include "throughput.h"
#include "diagnostics.h"
#include "work_clock.h"
#include "core_execution.h"
#include "lie/inference.h"
#include <pthread.h>
#include <stdatomic.h>

void lie_core_checkpoint_retain(lie_core_checkpoint *);
bool lie_core_checkpoint_admit(lie_core *, lie_job *, const lie_core_checkpoint_options *);
lie_status lie_core_checkpoint_begin(lie_core *, lie_job *, lie_error *);
lie_status lie_core_checkpoint_capture(lie_core *, lie_job *, lie_error *);
void lie_core_checkpoint_prefill_begin(lie_job *);

struct lie_job {
  lie_core *owner;
  lie_core_request request;
  void *request_storage;
  size_t request_bytes;
  bool automatic_output;
  unsigned output_limit; /* Worker-owned; input reservation remains immutable. */
  int32_t *output_ids;
  lie_token_logprobs *scores;
  size_t *score_offsets, visible_bytes, scored_bytes;
  float *reporting_logits;
  lie_stop_state stop;
  lie_reasoning_decoder reasoning;
  lie_reasoning_format reasoning_format; /* Immutable admission copy. */
  lie_reasoning_draft *reasoning_draft;
  bool close_repeated_reasoning_object, recover_reasoning_eos;
  bool thinking_started;
  lie_job_completion_info completion; /* Job gate; final physical observation. */
  lie_loop_options loop_options;
  lie_loop_detector *loop_detector;
  lie_loop_report loop_report; /* Job gate; accepted physical output only. */
  int32_t reasoning_close[LIE_REASONING_CLOSE_MAX];
  size_t reasoning_close_count, reasoning_close_offset;
  bool forcing_reasoning, has_answer, answer_non_whitespace, reasoning_budget_inherited;
  uint32_t reasoning_answer_reserve;
  bool require_reasoning_answer, require_reasoning_object;
  lie_flow *flow;
  lie_event_stream *events;
  unsigned
      output_mode; /* Single consumer: 0 unset, 1 legacy raw, 2 semantic. */
  char output_identity[64];
  atomic_uint refs;
  atomic_bool cancel;
  atomic_bool semantic_active, semantic_done;
  /* Metadata synchronized separately from the model; never holds GPU work. */
  pthread_mutex_t gate;
  lie_job_info info;
  uint64_t queue_enqueued_ns;
  bool queue_enqueued_valid, queue_started;
  lie_prefill_info prefill; /* Immutable job admission configuration. */
  uint64_t preparation_ticket; /* Owner-only; zero disables the prepared path. */
  size_t preparation_count;
  lie_work_ticket preparation_clock;
  bool preparation_timed, preparation_bound;
  lie_sequence *sequence; /* worker only */
  bool retirement_retained; /* Owner-only: pin host storage after close failure. */
  unsigned char cache_scope[32];
  unsigned char semantic_scope[32]; /* Image/chunk identity before steering composition. */
  lie_job_steering_info steering; /* Copied requests/snapshots under job gate. */
  lie_steering_schedule_info *schedule; /* Optional copied immutable steps. */
  int32_t *prompt;
  size_t tokens, fed;
  bool explicit_checkpoint, checkpoint_started, prompt_checkpoint_checked;
  uint64_t checkpoint_limit;
  uint64_t checkpoint_prefill_started, checkpoint_decode_started;
  size_t replay_until;
  lie_core_checkpoint *resume_checkpoint, *prompt_checkpoint;
  size_t checkpoint, next_continued, last_capture;
  size_t prompt_cache_frontier; /* Stable input state protected from later captures. */
  char *rendered;
  size_t rendered_bytes, rendered_capacity;
  size_t *text_offsets;
  bool text_lookup, text_complete, shutdown_saved, finish_pending;
  lie_cache_reason capture_pending;
  lie_cache_metadata restored_metadata;
  bool cache_checked, capture_checked;
  bool schedule_reuse_recorded;
  bool ssd_checked;
  uint64_t ssd_ticket;
  uint32_t position;   /* Last validated completed frontier; worker only. */
  uint64_t trace_id;   /* Immutable admission identity, independent of slot reuse. */
  uint64_t execution_ticket,execution_started;
  size_t execution_add;
  bool execution_clock_valid;
  bool executing;      /* Protected by owner gate; cancellation observation. */
  bool output_blocked; /* Worker-owned, aggregate snapshot under owner gate. */
  uint64_t diagnostic_decode_end, diagnostic_service_end, diagnostic_blocked;
  lie_prompt_budget_info prompt_budget; /* Owner only, published at retirement. */
};
typedef struct {
  lie_sequence *sequence;
  int32_t *tokens;
  size_t count;
  char *text;
  size_t text_bytes;
  unsigned char scope[32];
  uint32_t flags;
  uint64_t used;
} lie_resident_slot;
typedef struct {
  lie_sequence *sequence;
  lie_job *job;
  int32_t *tokens;
  char *text;
} lie_retiring_sequence;
struct lie_core {
  pthread_t thread;
  pthread_mutex_t gate;
  atomic_bool stop;
  lie_core_info info;
  lie_attention_dispatch_info attention_dispatch;
  lie_kernel_plan_info kernel_plan;
  lie_core_options options;
  lie_generation_policy generation_policy;
  lie_reasoning_format reasoning_format; /* Owner-published with READY. */
  lie_loop_info loops; /* Core gate; shared authoritative observations. */
  lie_completion_info completions; /* Core gate; one latest record, all counts. */
  lie_prefill_info prefill; /* Configuration protected by the core gate. */
  char *path;
  char output_namespace[33]; /* Independent of HTTP; unique across core
                                restarts. */
  char *mtp_path, *vision_path;
  char *steering_path;
  lie_steering_model_options steering_options;
  lie_steering_model_info steering_info; /* Immutable READY admission record. */
  lie_job *jobs[LIE_CORE_JOBS];
  unsigned preparing; /* Bounded admission copies, protected by gate. */
  int wake, notice;
  lie_model *model;
  lie_core_execution *execution; /* Core-owned, vendor-neutral region executor. */
  lie_core_expert_stream_info execution_info; /* Published under core gate. */
  struct {
    lie_inference_row rows[LIE_CORE_JOBS];
    size_t indices[LIE_CORE_JOBS],count;
    bool forced[LIE_CORE_JOBS],clock_valid;
    lie_inference_batch batch;
    uint64_t ticket,started;
  } execution_decode;
  lie_retiring_sequence retiring_sequences[LIE_DECODE_MAX_ROWS]; /* Owner-only. */
  lie_core_retirement_info retirement; /* Published under core gate. */
  bool retirement_started, retirement_retry_requested; /* Core gate. */
  lie_resident_slot resident[LIE_DECODE_MAX_ROWS]; /* Idle slots, owner only. */
  bool live_supported;
  bool preparation_progress_needed; /* Owner-only ticket or FD transition. */
  lie_prefix_cache cache;
  lie_store *store;
  char *ssd_path;
  lie_job *dispatch; /* Pinned worker job, protected by owner gate. */
  lie_job *cold_prefill_owner; /* Borrowed owner slot until prefill retirement. */
  bool cold_decode_due; /* One decode opportunity between cold prompts. */
  lie_scheduler scheduler; /* State/trace protected by the core gate. */
  lie_throughput_info throughput; /* Same completed-call clocks; core gate. */
  lie_diagnostics_info diagnostics; /* Optional, core gate; no extra owner. */
  lie_core_sampling_observer sampling_observer; /* Immutable while jobs exist. */
  bool sampling_first_dispatch_only;
  lie_core_sampling_info sampling_observation; /* Counters under core gate. */
  uint64_t diagnostics_revision;
  lie_preparation_api preparation; /* Owner-only immutable capability. */
  lie_preparation_info preparation_info; /* Owner-published under core gate. */
  uint32_t preparation_outstanding;
  lie_work_clock prefill_clock; /* Owner only; public counters use the gate. */
  lie_work_clock_info prefill_published;
  lie_prompt_budget_info prompt_budget; /* Latest retirement; core gate. */
};
/* Owner-only admission data. Keep the public aggregate snapshot out of the
 * prefill/decode turn while reading every decision field under one core gate. */
typedef struct {
  lie_core_state state;
  unsigned active;
  bool has_error;
  uint32_t vocab_tokens, native_batch_capacity, speculative_supported;
  uint32_t mtp_max_output_tokens;
  lie_schedule_mode schedule_mode;
  uint32_t vision_format_mask, vision_max_pixels, vision_max_encoded_bytes;
} lie_core_owner_view;
static inline lie_core_owner_view lie_core_owner_snapshot(lie_core *w) {
  pthread_mutex_lock(&w->gate);
  lie_core_owner_view view = {
      .state = w->info.state,
      .active = w->info.active,
      .has_error = w->info.error[0] != 0,
      .vocab_tokens = w->info.model.vocab_tokens,
      .native_batch_capacity = w->info.model.native_batch_capacity,
      .speculative_supported = w->info.model.speculative_supported,
      .mtp_max_output_tokens = w->info.mtp.max_output_tokens,
      .schedule_mode = w->scheduler.info.mode,
      .vision_format_mask = w->info.vision.format_mask,
      .vision_max_pixels = w->info.vision.max_pixels,
      .vision_max_encoded_bytes = w->info.vision.max_encoded_bytes,
  };
  pthread_mutex_unlock(&w->gate);
  return view;
}
typedef enum {
  LIE_PREP_WAIT,
  LIE_PREP_READY,
  LIE_PREP_FINISHED
} lie_prepare_result;
typedef enum {
  OWNER_CONTINUE,
  OWNER_WAIT,
  OWNER_PROGRESS,
} lie_owner_transition;
typedef struct {
  lie_vision_prompt *vision; /* Transferred to admission, then closed. */
  const lie_chat_tool *tools; /* Borrowed from the job's owned request. */
  size_t tool_count;
} lie_core_prompt_preparation;

void lie_worker_signal_fd(int fd);
bool lie_core_owner_wait(lie_core *w, bool profile, uint64_t profile_revision);
/* The sole owner thread opens, validates and publishes model readiness once. */
void lie_core_model_admit(lie_core *w, lie_error *error_out);
lie_status lie_core_validate_kernel_plan(const lie_kernel_plan_info *plan,
                                         lie_error *error);
lie_status lie_core_publish_kernel_dispatch(lie_core *w, lie_error *error);

/* One owner-side retirement path; FINISH may release the worker's last ref. */
void lie_core_set_output_blocked(lie_core *w, lie_job *j, bool value);
void lie_core_job_drop(lie_job *j);
void lie_core_publish_outcome(lie_job *j, lie_job_finish finish,
                              const char *message);
bool lie_core_preparation_clock_init(lie_work_clock *);
void lie_core_preparation_end(lie_job *, lie_status, uint64_t, uint64_t, bool);
lie_status lie_core_preparation_release(lie_job *, lie_status, lie_error *);
void lie_core_finish_job(lie_core *w, size_t index, lie_job_finish finish,
                         const char *message);
lie_status lie_core_sequence_retire(lie_core *, lie_sequence **, lie_job *,
                                    int32_t **, char **, lie_error *);
void lie_core_retire_owner(lie_core *);

/* Direct owner hooks used by the cache module; no second scheduler. */
bool lie_worker_clock_ns(uint64_t *out);
void lie_worker_trace_job_locked(lie_core *w, lie_job *j,
                                 lie_trace_kind kind, lie_status status,
                                 uint32_t position, uint32_t tokens,
                                 uint64_t duration, bool valid);
void lie_worker_poison(lie_core *w, const lie_error *error);
void lie_worker_publish_attention_dispatch(lie_core *w);
lie_status lie_core_steering_refresh(lie_job *j, lie_error *error);
uint64_t lie_core_steering_boundary(const lie_job *j);
bool lie_core_steering_settings_valid(const lie_steering_settings *settings);
lie_status lie_core_steering_apply(lie_job *j, lie_error *error);
lie_status lie_core_steering_schedule_apply(lie_job *j, lie_error *error);
lie_prepare_result lie_core_prepare_job(lie_core *w, size_t index,
                                        const lie_core_owner_view *info);
lie_status lie_core_prepare_scope(lie_job *, lie_vision_prompt *, lie_error *);
bool lie_core_resident_text(const lie_core *, const lie_job *);
lie_status lie_core_resident_acquire(lie_core *, lie_job *, lie_sequence **,
                                    lie_error *);
lie_status lie_core_resident_retain(lie_core *, lie_job *, lie_sequence **,
                                   lie_job_finish, lie_error *);
lie_status lie_core_resident_close(lie_core *, lie_error *);
lie_status lie_core_configure_sequence(lie_core *w, lie_job *j,
                                       lie_sequence *sequence,
                                       lie_vision_prompt **vision,
                                       const lie_chat_tool *tools,
                                       size_t tool_count,
                                       const lie_core_owner_view *info,
                                       lie_error *error);
lie_prepare_result lie_core_prepare_prompt(lie_core *w, size_t index,
                                           const lie_core_owner_view *info,
                                           lie_core_prompt_preparation *out);
lie_status lie_core_close_vision_prompt(lie_vision_prompt **vision,
                                        lie_error *error);
void lie_core_append_lifecycle_error(lie_error *error,
                                     const lie_error *secondary,
                                     const char *phase,
                                     const char *fallback);
bool lie_core_decode_ready(lie_core *w);
bool lie_core_owner_step(lie_core *w, size_t index, lie_host_cpu_probe *host);
lie_owner_transition lie_core_owner_finish_capture(
    lie_core *w, lie_job *j, size_t index, const lie_core_owner_view *wi,
    lie_host_cpu_probe *host, lie_error *error);
lie_owner_transition lie_core_owner_restore_cache(
    lie_core *w, lie_job *j, size_t index, lie_host_cpu_probe *host,
    lie_error *error, bool *changed);
void lie_core_schedule_owner_turn(lie_core *w, lie_schedule_mode mode,
                                  lie_host_cpu_probe *host, bool *progress,
                                  size_t *present);
bool lie_core_schedule_cold_prefill(lie_core *w, lie_job *j);
/* Only validated reuse and outstanding provider work can advance beside a
 * cold owner. The scheduler handles cancellations separately. */
static inline bool lie_core_can_run_beside_cold_owner(const lie_job *peer) {
  return peer->execution_ticket ||
         (peer->info.cached_tokens && !peer->replay_until);
}
/* Caller holds the core gate and has retired numerical/preparation loans. */
void lie_core_schedule_release_cold_locked(lie_core *w, lie_job *j, lie_status status);
bool lie_core_prefill_step(lie_core *w, lie_job *j, size_t index,
                           lie_error *error);
bool lie_core_prefill_execute(lie_core *w, lie_job *j, size_t index,
                              size_t add, lie_error *error);
void lie_core_preparation_collect(lie_core *w);

bool lie_core_cache_append_text(lie_job *j, const char *text, size_t bytes);
bool lie_core_cache_render_prompt(lie_core *w, lie_job *j);
void lie_core_cache_checkpoint_targets(lie_core *w, lie_job *j);
const char *lie_core_cache_lookup_text(lie_job *j, size_t *bytes);
size_t lie_core_cache_steering_restore_limit(const lie_job *j);
lie_status lie_core_cache_step(lie_core *w, lie_job *j, bool restore,
                               lie_cache_reason reason, lie_error *error);
bool lie_core_ssd_collect(lie_core *w);

#endif
