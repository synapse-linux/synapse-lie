/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "core_clock.h"

typedef enum {
  OWNER_CONTINUE,
  OWNER_WAIT,
  OWNER_PROGRESS,
} owner_transition;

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

/* A pending capture cannot retire until the store has no previous write.
 * Keep the job slot owned throughout the wait, capture and finish transition. */
static owner_transition owner_finish_capture(lie_core *w, lie_job *j,
                                             size_t index,
                                             const lie_core_owner_view *wi,
                                             lie_host_cpu_probe *host,
                                             lie_error *error) {
  if (!j->capture_pending || atomic_load(&j->cancel) ||
      wi->state == LIE_FAILED)
    return OWNER_CONTINUE;
  lie_store_info store;
  uint64_t cpu_started = lie_host_cpu_mark(host);
  lie_store_snapshot(w->store, &store);
  lie_host_cpu_add(host, cpu_started, &host->snapshot_ns);
  if (store.pending)
    return OWNER_WAIT;
  lie_cache_reason reason = j->capture_pending;
  j->capture_pending = LIE_CACHE_UNKNOWN;
  lie_status rc = lie_core_cache_step(w, j, false, reason, error);
  if (rc != LIE_OK && rc != LIE_CANCELLED) {
    lie_worker_poison(w, error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
    return OWNER_PROGRESS;
  }
  if (j->finish_pending)
    lie_core_finish_job(w, index, j->info.finish, NULL);
  return OWNER_PROGRESS;
}

/* RAM restore precedes the asynchronous SSD read. A pending ticket yields
 * without advancing the input frontier or starting numerical work. */
static owner_transition owner_restore_cache(lie_core *w, lie_job *j,
                                            size_t index,
                                            lie_host_cpu_probe *host,
                                            lie_error *error, bool *changed) {
  if (w->options.prefix_cache_bytes && !j->cache_checked) {
    j->cache_checked = true;
    *changed = true;
    lie_status rc = lie_core_cache_step(w, j, true, LIE_CACHE_UNKNOWN, error);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED)
        lie_worker_poison(w, error);
      lie_core_finish_job(w, index,
                          rc == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                              : LIE_FINISH_BACKEND,
                          error->message);
      return OWNER_PROGRESS;
    }
    if (j->fed >= j->checkpoint)
      j->capture_checked = true;
    if (atomic_load(&j->cancel)) {
      lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
      return OWNER_PROGRESS;
    }
  }
  if (w->store && !j->ssd_checked && !j->fed) {
    if (j->ssd_ticket)
      return OWNER_WAIT;
    size_t key_bytes;
    const char *key = lie_core_cache_lookup_text(j, &key_bytes);
    j->ssd_ticket =
        j->text_lookup
            ? lie_store_read_text_scoped_key(
                  w->store, key, key_bytes, j->prefill.chunk_tokens,
                  j->request.cache.flags, j->cache_scope)
            : lie_store_read_scoped_key(
                  w->store, j->prompt,
                  lie_core_cache_steering_restore_limit(j),
                  j->prefill.chunk_tokens, j->request.cache.flags,
                  j->cache_scope);
    if (j->ssd_ticket)
      return OWNER_PROGRESS;
    lie_store_info store;
    uint64_t cpu_started = lie_host_cpu_mark(host);
    lie_store_snapshot(w->store, &store);
    lie_host_cpu_add(host, cpu_started, &host->snapshot_ns);
    if (store.pending)
      return *changed ? OWNER_PROGRESS : OWNER_WAIT;
    j->ssd_checked = true; /* Allocation refusal before input mutation. */
  }
  return OWNER_CONTINUE;
}

static owner_transition owner_prepare_sequence(lie_core *w, lie_job *j,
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

static owner_transition owner_apply_steering(lie_core *w, lie_job *j,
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

static owner_transition owner_gate_job(lie_core *w, lie_job *j,
                                       size_t index,
                                       const lie_core_owner_view *wi) {
  if (atomic_load(&w->stop) && !atomic_load(&j->cancel) && j->sequence &&
      !wi->has_error && w->options.cache_policy.enabled &&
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
  owner_transition transition =
      owner_finish_capture(w, j, index, &wi, host, &error);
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
  transition = owner_restore_cache(w, j, index, host, &error, &changed);
  if (transition != OWNER_CONTINUE)
    return transition == OWNER_PROGRESS;
  transition = owner_apply_steering(w, j, index, host, &error);
  if (transition != OWNER_CONTINUE)
    return transition == OWNER_PROGRESS;
  if (j->fed < j->tokens)
    return lie_core_prefill_step(w, j, index, &error);
  /* A full cache restore can make a new row decode-ready without a prefill
   * call. Reconsider readiness before sleeping even if no flow signal arrives. */
  return changed;
}
