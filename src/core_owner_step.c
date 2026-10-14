/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "core_clock.h"

/* One owner turn for one admitted slot; the worker retains slot ownership. */
bool lie_core_owner_step(lie_core *w, size_t index, lie_host_cpu_probe *host) {
  lie_job *j = w->jobs[index];
  if (!j)
    return false;
  if (!j->queue_started) {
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
  bool changed=false;
  lie_error error = {0};
  lie_core_info wi;
  uint64_t cpu_started=lie_host_cpu_mark(host);
  lie_core_snapshot(w, &wi);
  lie_host_cpu_add(host,cpu_started,&host->snapshot_ns);
  if (j->preparation_ticket && (atomic_load(&j->cancel)||atomic_load(&w->stop)||wi.state==LIE_FAILED)) {
    lie_status retiring=wi.state==LIE_FAILED?LIE_BACKEND_FAILED:LIE_CANCELLED;
    if (lie_core_preparation_release(j,retiring,&error)!=LIE_OK) {
      lie_worker_poison(w,&error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
    }
    /* Detaching the pending plan permits the existing shutdown capture of
     * the last completed frontier. Independent I/O storage still drains. */
  }
  if (j->capture_pending && !atomic_load(&j->cancel) &&
      wi.state != LIE_FAILED) {
    lie_store_info store;
    cpu_started=lie_host_cpu_mark(host);
    lie_store_snapshot(w->store, &store);
    lie_host_cpu_add(host,cpu_started,&host->snapshot_ns);
    if (store.pending)
      return false;
    lie_cache_reason reason = j->capture_pending;
    j->capture_pending = LIE_CACHE_UNKNOWN;
    lie_status rc = lie_core_cache_step(w, j, false, reason, &error);
    if (rc != LIE_OK && rc != LIE_CANCELLED) {
      lie_worker_poison(w, &error);
      lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error.message);
      return true;
    }
    if (j->finish_pending) {
      lie_core_finish_job(w, index, j->info.finish, NULL);
      return true;
    }
    return true;
  }
  if (atomic_load(&w->stop) && !atomic_load(&j->cancel) && j->sequence &&
      !wi.error[0] && w->options.cache_policy.enabled &&
      w->options.cache_policy.capture_finish && !j->shutdown_saved &&
      (w->options.prefix_cache_bytes || w->store) && j->position &&
      j->position >= w->options.cache_policy.min_tokens) {
    j->shutdown_saved = true;
    j->capture_pending = LIE_CACHE_SHUTDOWN;
    return true;
  }
  if (atomic_load(&j->cancel) || atomic_load(&w->stop)) {
    lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return true;
  }
  if (wi.state == LIE_FAILED) {
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, "backend_failed");
    return true;
  }
  if (!j->sequence) {
    cpu_started=lie_host_cpu_mark(host);
    lie_prepare_result prepared = lie_core_prepare_job(w, index, &wi);
    lie_host_cpu_add(host,cpu_started,&host->prepare_ns);
    if (prepared == LIE_PREP_WAIT)
      return false;
    if (prepared == LIE_PREP_FINISHED)
      return true;
    changed = true;
  }
  if (atomic_load(&j->cancel)) {
    lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
    return true;
  }
  if (w->options.prefix_cache_bytes && !j->cache_checked) {
    j->cache_checked = true;
    changed=true;
    lie_status rc = lie_core_cache_step(w, j, true, LIE_CACHE_UNKNOWN, &error);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED)
        lie_worker_poison(w, &error);
      lie_core_finish_job(w, index,
                 rc == LIE_CANCELLED ? LIE_FINISH_CANCEL : LIE_FINISH_BACKEND,
                 error.message);
      return true;
    }
    if (j->fed >= j->checkpoint)
      j->capture_checked = true;
    if (atomic_load(&j->cancel)) {
      lie_core_finish_job(w, index, LIE_FINISH_CANCEL, "cancelled");
      return true;
    }
  }
  if (w->store && !j->ssd_checked && !j->fed) {
    if (j->ssd_ticket)
      return false;
    size_t key_bytes;
    const char *key = lie_core_cache_lookup_text(j, &key_bytes);
    j->ssd_ticket =
        j->text_lookup
            ? lie_store_read_text_scoped_key(w->store, key, key_bytes,
                                      j->prefill.chunk_tokens, j->request.cache.flags,j->cache_scope)
            : lie_store_read_scoped_key(w->store, j->prompt, lie_core_cache_steering_restore_limit(j),
                                        j->prefill.chunk_tokens,
                                        j->request.cache.flags, j->cache_scope);
    if (j->ssd_ticket)
      return true;
    lie_store_info store;
    cpu_started=lie_host_cpu_mark(host);
    lie_store_snapshot(w->store, &store);
    lie_host_cpu_add(host,cpu_started,&host->snapshot_ns);
    if (store.pending)
      return changed;      /* Other rows may still prefill/decode. */
    j->ssd_checked = true; /* Allocation/budget refusal before any mutation. */
  }
  if(!j->preparation_ticket){
  cpu_started=lie_host_cpu_mark(host);
  lie_status applied=lie_core_steering_apply(j,&error);
  lie_host_cpu_add(host,cpu_started,&host->steering_ns);
  if(applied!=LIE_OK){
    lie_worker_poison(w,&error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error.message);return true;
  }
  cpu_started=lie_host_cpu_mark(host);
  lie_status planned=lie_core_steering_schedule_apply(j,&error);
  lie_host_cpu_add(host,cpu_started,&host->steering_ns);
  if(planned!=LIE_OK){
    if(planned==LIE_BACKEND_FAILED)lie_worker_poison(w,&error);
    lie_core_finish_job(w,index,planned==LIE_BACKEND_FAILED?LIE_FINISH_BACKEND:planned==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_INVALID,error.message);return true;
  }
  }
  if (j->fed < j->tokens)
    return lie_core_prefill_step(w, j, index, &error);
  /* A full cache restore can make a new row decode-ready without a prefill
   * call. Reconsider readiness before sleeping even if no flow signal arrives. */
  return changed;
}
