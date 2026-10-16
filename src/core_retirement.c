/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Only the device owner touches handles. Public snapshots/retry requests use
 * the core gate and never call a provider. No allocation is needed on failure. */
static lie_status refused(lie_error *error, const char *message) {
  if (error) snprintf(error->message, sizeof(error->message), "%s", message);
  return LIE_INVALID;
}

void lie_core_retirement_info_init(lie_core_retirement_info *info) {
  if (info) *info = (lie_core_retirement_info){
      .abi_version=LIE_CORE_RETIREMENT_ABI, .struct_bytes=sizeof(*info)};
}

lie_status lie_core_retirement_snapshot(lie_core *w,
    lie_core_retirement_info *out, lie_error *error) {
  if (!w || !out || out->abi_version != LIE_CORE_RETIREMENT_ABI ||
      out->struct_bytes != sizeof(*out))
    return refused(error, "invalid core retirement snapshot");
  pthread_mutex_lock(&w->gate);
  *out = w->retirement;
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
}

lie_status lie_core_retirement_retry(lie_core *w, lie_error *error) {
  if (!w) return refused(error, "missing core retirement owner");
  pthread_mutex_lock(&w->gate);
  if (!w->retirement.blocked) {
    pthread_mutex_unlock(&w->gate);
    return refused(error, "core retirement is not awaiting a retry");
  }
  w->retirement.blocked = false;
  w->retirement_retry_requested = true;
  pthread_mutex_unlock(&w->gate);
  lie_worker_signal_fd(w->wake);
  return LIE_OK;
}

static lie_status checked_sequence_close(lie_sequence **sequence,
                                         lie_error *error) {
  lie_status status = lie_sequence_close(sequence, error);
  if (status == LIE_OK && *sequence) {
    if (error) snprintf(error->message, sizeof(error->message),
                        "sequence close succeeded with a retained handle");
    status = LIE_BACKEND_FAILED;
  }
  return status;
}

lie_status lie_core_sequence_retire(lie_core *w, lie_sequence **sequence,
    lie_job *job, int32_t **tokens, char **text, lie_error *error) {
  if (!*sequence) return LIE_OK;
  lie_status status = checked_sequence_close(sequence, error);
  if (*sequence) {
    size_t i = 0;
    while (i < LIE_DECODE_MAX_ROWS && w->retiring_sequences[i].sequence) ++i;
    /* Active + resident + a partially admitted sequence cannot exceed the
     * admitted device reservation. A broken provider/core invariant must not
     * turn into an unowned live handle. */
    if (i == LIE_DECODE_MAX_ROWS) abort();
    lie_retiring_sequence *held = &w->retiring_sequences[i];
    held->sequence = *sequence;
    *sequence = NULL;
    /* A failed queue drain may still borrow host request or live-prefix
     * storage. Keep it with the handle, independent of consumer job release. */
    if (job) {
      lie_job_retain(job);
      job->retirement_retained = true;
      held->job = job;
    }
    if (tokens) { held->tokens = *tokens; *tokens = NULL; }
    if (text) { held->text = *text; *text = NULL; }
    pthread_mutex_lock(&w->gate);
    ++w->retirement.retained_sequences;
    pthread_mutex_unlock(&w->gate);
  }
  return status;
}

/* One explicit shutdown attempt. Retry existing handles before evicting idle
 * slots, so a handle first retained here is not immediately retried. */
static bool retire_owner(lie_core *w) {
  lie_error error = {0};
  for (size_t i = 0; i < LIE_DECODE_MAX_ROWS; ++i) {
    lie_retiring_sequence *held = &w->retiring_sequences[i];
    if (!held->sequence) continue;
    lie_error next = {0};
    lie_status status = checked_sequence_close(&held->sequence, &next);
    if (status != LIE_OK)
      lie_core_append_lifecycle_error(&error, &next, "sequence close",
                                      "sequence_close_failed");
    if (!held->sequence) {
      free(held->tokens);free(held->text);
      if (held->job) lie_core_job_drop(held->job);
      *held = (lie_retiring_sequence){0};
      pthread_mutex_lock(&w->gate);
      --w->retirement.retained_sequences;
      pthread_mutex_unlock(&w->gate);
    }
  }
  lie_error next = {0};
  if (lie_core_resident_close(w, &next) != LIE_OK)
    lie_core_append_lifecycle_error(&error, &next, "resident close",
                                    "resident_close_failed");
  if (!w->retirement.attempts) {
    /* Preserve idle-slot -> independent writer/cache -> model close order. */
    lie_store_close(&w->store);
    lie_prefix_cache_clear(&w->cache);
    pthread_mutex_lock(&w->gate);
    w->info.cache = w->cache.info;
    pthread_mutex_unlock(&w->gate);
  }
  bool sequences = false;
  for (size_t i = 0; i < LIE_DECODE_MAX_ROWS; ++i)
    sequences = sequences || w->retiring_sequences[i].sequence != NULL;
  if (!sequences && w->model) {
    next = (lie_error){0};
    lie_status status = lie_model_close(&w->model, &next);
    if (status == LIE_OK && w->model) {
      snprintf(next.message, sizeof(next.message),
               "model close succeeded with a retained handle");
      status = LIE_BACKEND_FAILED;
    }
    if (status != LIE_OK)
      lie_core_append_lifecycle_error(&error, &next, "model close",
                                      "model_close_failed");
  }
  bool pending = sequences || w->model != NULL;
  pthread_mutex_lock(&w->gate);
  if (error.message[0]) {
    lie_error combined = {0};
    snprintf(combined.message, sizeof(combined.message), "%s", w->info.error);
    lie_core_append_lifecycle_error(&combined, &error, "retirement",
                                    "owner_retirement_failed");
    snprintf(w->info.error, sizeof(w->info.error), "%s", combined.message);
  }
  ++w->retirement.attempts;
  w->retirement.model_retained = w->model != NULL;
  w->retirement.blocked = pending;
  w->info.state = pending ? LIE_FAILED : LIE_STOPPED;
  pthread_mutex_unlock(&w->gate);
  lie_worker_signal_fd(w->notice);
  return !pending;
}

void lie_core_retire_owner(lie_core *w) {
  pthread_mutex_lock(&w->gate);
  w->retirement_started = true;
  pthread_mutex_unlock(&w->gate);
  for (;;) {
    if (retire_owner(w)) return;
    /* A permanent device fault stays owned and observable. No busy polling,
     * repeated SDK calls, or successful STOPPED publication on a live handle. */
    for (;;) {
      pthread_mutex_lock(&w->gate);
      bool retry = w->retirement_retry_requested;
      w->retirement_retry_requested = false;
      pthread_mutex_unlock(&w->gate);
      if (retry) break;
      (void)lie_core_owner_wait(w, false, 0);
    }
  }
}
