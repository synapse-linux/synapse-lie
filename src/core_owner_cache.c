/* SPDX-License-Identifier: MIT */
#include "core_clock.h"
#include "worker_internal.h"
#include <stdio.h>

/* A pending capture cannot retire until the store has no previous write.
 * Keep the job slot owned throughout the wait, capture and finish transition.
 */
lie_owner_transition
lie_core_owner_finish_capture(lie_core *w, lie_job *j, size_t index,
                              const lie_core_owner_view *wi,
                              lie_host_cpu_probe *host, lie_error *error) {
  if (!j->capture_pending || atomic_load(&j->cancel) || wi->state == LIE_FAILED)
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
lie_owner_transition lie_core_owner_restore_cache(lie_core *w, lie_job *j,
                                                  size_t index,
                                                  lie_host_cpu_probe *host,
                                                  lie_error *error,
                                                  bool *changed) {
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
                  w->store, j->prompt, lie_core_cache_steering_restore_limit(j),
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
