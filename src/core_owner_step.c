/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "core_clock.h"
#include "core_expert_stream.h"
#include <stdio.h>

static void owner_mark_queue_start(lie_job *j) {
  if (j->queue_started)
    return;
  uint64_t started = 0;
  bool started_ok = lie_core_queue_clock_ns(&started);
  j->queue_started = true;
  pthread_mutex_lock(&j->gate);
  if (!j->queue_enqueued_valid || !started_ok ||
      started < j->queue_enqueued_ns) {
    j->info.queue_timing_valid = false;
  } else {
    j->info.queue_ns = started - j->queue_enqueued_ns;
    j->info.queue_timing_valid = true;
  }
  pthread_mutex_unlock(&j->gate);
}

static lie_owner_transition owner_prepare_sequence(lie_core *w, lie_job *j,
                                               size_t index,
                                               const lie_core_owner_view *wi,
                                               lie_host_cpu_probe *host,
                                               bool *changed) {
  if (j->sequence)
    return OWNER_CONTINUE;
  uint64_t cpu_started = lie_host_cpu_mark(host);
  lie_prepare_result prepared = lie_core_prepare_job(w, index, wi);
  lie_host_cpu_add(host, cpu_started, &host->prepare_ns);
  if (prepared == LIE_PREP_WAIT)
    return OWNER_WAIT;
  if (prepared == LIE_PREP_FINISHED)
    return OWNER_PROGRESS;
  *changed = true;
  return OWNER_CONTINUE;
}

static lie_owner_transition owner_apply_steering(lie_core *w, lie_job *j,
                                             size_t index,
                                             lie_host_cpu_probe *host,
                                             lie_error *error) {
  uint64_t cpu_started = lie_host_cpu_mark(host);
  lie_status applied = lie_core_steering_apply(j, error);
  lie_host_cpu_add(host, cpu_started, &host->steering_ns);
  if (applied != LIE_OK) {
    lie_worker_poison(w, error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
    return OWNER_PROGRESS;
  }
  cpu_started = lie_host_cpu_mark(host);
  lie_status planned = lie_core_steering_schedule_apply(j, error);
  lie_host_cpu_add(host, cpu_started, &host->steering_ns);
  if (planned != LIE_OK) {
    if (planned == LIE_BACKEND_FAILED)
      lie_worker_poison(w, error);
    lie_core_finish_job(w, index,
                        planned == LIE_BACKEND_FAILED
                            ? LIE_FINISH_BACKEND
                            : planned == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                                       : LIE_FINISH_INVALID,
                        error->message);
    return OWNER_PROGRESS;
  }
  return OWNER_CONTINUE;
}

static lie_owner_transition owner_gate_job(lie_core *w, lie_job *j,
                                       size_t index,
                                       const lie_core_owner_view *wi) {
  if (atomic_load(&w->stop) && !atomic_load(&j->cancel) && j->sequence &&
      !wi->has_error && !j->explicit_checkpoint && w->options.cache_policy.enabled &&
      w->options.cache_policy.capture_finish && !j->shutdown_saved &&
      (w->options.prefix_cache_bytes || w->store) && j->position &&
      j->position >= w->options.cache_policy.min_tokens) {
    j->shutdown_saved = true;
    j->capture_pending = LIE_CACHE_SHUTDOWN;
    return OWNER_PROGRESS;
  }
  if (atomic_load(&j->cancel) || atomic_load(&w->stop)) {
    lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return OWNER_PROGRESS;
  }
  if (wi->state == LIE_FAILED) {
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, "backend_failed");
    return OWNER_PROGRESS;
  }
  return OWNER_CONTINUE;
}

/* One owner turn for one admitted slot; the worker retains slot ownership. */
bool lie_core_owner_step(lie_core *w, size_t index, lie_host_cpu_probe *host) {
  lie_job *j = w->jobs[index];
  if (!j)
    return false;
  owner_mark_queue_start(j);
  bool changed=false;
  lie_error error = {0};
  lie_core_owner_view wi;
  uint64_t cpu_started=lie_host_cpu_mark(host);
  wi = lie_core_owner_snapshot(w);
  lie_host_cpu_add(host,cpu_started,&host->snapshot_ns);
  /* An accepted region call pins sequence, prompt and preparation ticket.
   * Neither cancellation, captures nor steering can retire/mutate that frontier
   * until numerical completion AND the last weight consumer have retired. */
  if(w->execution && wi.state==LIE_FAILED)lie_core_expert_stream_collect(w);
  if(j->execution_ticket)
    return lie_core_prefill_execute(w,j,index,j->execution_add,&error);
  if(w->execution && j->executing)return false; /* Shared decode call owns it. */
  if (j->preparation_ticket && (atomic_load(&j->cancel)||atomic_load(&w->stop)||wi.state==LIE_FAILED)) {
    lie_status retiring=wi.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_CANCELLED;
    if (lie_core_preparation_release(j,retiring,&error)!=LIE_OK) {
      lie_error combined = {0};
      snprintf(combined.message, sizeof(combined.message), "%s",
               retiring == LIE_CANCELLED ? "cancelled" : "backend_failed");
      lie_core_append_lifecycle_error(&combined, &error, "preparation release",
                                      "prefill_preparation_release_failed");
      error = combined;
      lie_worker_poison(w,&error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
    }
    /* Detaching the pending plan permits the existing shutdown capture of
     * the last completed frontier. Independent I/O storage still drains. */
  }
  lie_owner_transition transition =
      lie_core_owner_finish_capture(w, j, index, &wi, host, &error);
  if (transition != OWNER_CONTINUE)
    return transition == OWNER_PROGRESS;
  transition = owner_gate_job(w, j, index, &wi);
  if (transition != OWNER_CONTINUE)
    return transition == OWNER_PROGRESS;
  transition = owner_prepare_sequence(w, j, index, &wi, host, &changed);
  if (transition != OWNER_CONTINUE)
    return transition == OWNER_PROGRESS;
  if (atomic_load(&j->cancel)) {
    lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return true;
  }
  /* A preparation ticket pins the next physical frontier. No cache restore
   * or steering mutation may intervene before its bind/prefill/release. */
  if (!j->preparation_ticket) {
    transition = lie_core_owner_restore_cache(w, j, index, host, &error, &changed);
    if (transition != OWNER_CONTINUE)
      return transition == OWNER_PROGRESS;
    transition = owner_apply_steering(w, j, index, host, &error);
    if (transition != OWNER_CONTINUE)
      return transition == OWNER_PROGRESS;
  }
  if (wi.schedule_mode == LIE_SCHEDULE_COLD_EXCLUSIVE &&
      !lie_core_schedule_cold_prefill(w, j))
    return changed;
  if (j->fed < j->tokens)
    return lie_core_prefill_step(w, j, index, &error);
  /* A full cache restore can make a new row decode-ready without a prefill
   * call. Reconsider readiness before sleeping even if no flow signal arrives. */
  return changed;
}
