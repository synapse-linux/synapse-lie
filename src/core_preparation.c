/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>

void lie_core_preparation_collect(lie_core *w) {
  if (!w->preparation_progress_needed)
    return;
  w->preparation_progress_needed = false;
  if (!w->preparation.progress || !w->preparation_outstanding)
    return;
  lie_error error = {0};
  lie_status rc = w->preparation.progress(w->model,
                                          &w->preparation_outstanding, &error);
  if (rc != LIE_OK) {
    if (!error.message[0])
      snprintf(error.message, sizeof(error.message),
               "prefill_preparation_progress_failed");
    lie_worker_poison(w, &error);
  }
}

lie_status lie_core_preparation_release(lie_job *j, lie_error *error) {
  if (!j->preparation_ticket)
    return LIE_OK;
  lie_core *w = j->owner;
  lie_status rc = w->preparation.release(w->model, j->preparation_ticket,
                                         error);
  /* The provider detaches borrowed input even on failure; only its progress
   * callback may retain independently owned I/O. A partially retired ticket
   * must not be sent to release again by cancellation or job retirement. */
  j->preparation_ticket = 0;
  j->preparation_count = 0;
  w->preparation_progress_needed = true;
  return rc;
}

static size_t prefill_add(const lie_core *w, const lie_job *j, size_t fed) {
  if (fed >= j->tokens)
    return 0;
  uint64_t boundary = lie_core_steering_boundary(j);
  if (boundary <= fed)
    return 0;
  size_t add = j->tokens - fed;
  if (add > j->prefill.chunk_tokens)
    add = j->prefill.chunk_tokens;
  if (boundary - fed < add)
    add = (size_t)(boundary - fed);
  if (w->options.cache_policy.enabled) {
    if (j->checkpoint > fed && j->checkpoint - fed < add)
      add = j->checkpoint - fed;
    if (j->next_continued > fed && j->next_continued - fed < add)
      add = j->next_continued - fed;
  }
  return add;
}

static size_t prefill_lookahead(lie_core *w, const lie_job *j, size_t next) {
  size_t add = prefill_add(w, j, next);
  if (!add || (w->options.cache_policy.enabled &&
               (next == j->checkpoint || next == j->next_continued)))
    return 0;
  pthread_mutex_lock(&w->gate);
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    const lie_job *peer = w->jobs[i];
    if (!peer || peer == j || atomic_load(&peer->cancel))
      continue;
    if ((!peer->sequence && w->info.active < w->options.max_active) ||
        (peer->sequence && peer->fed < peer->tokens &&
         !peer->preparation_ticket)) {
      add = 0;
      break;
    }
  }
  pthread_mutex_unlock(&w->gate);
  return add;
}

/* Called only for a prepared job with remaining input, by the worker owner. */
bool lie_core_prefill_step(lie_core *w, lie_job *j, size_t index,
                           lie_error *error) {
  size_t add = prefill_add(w, j, j->fed);
  if (!add) {
    snprintf(error->message, sizeof(error->message),
             "prefill_frontier_has_no_valid_chunk");
    lie_worker_poison(w, error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
    return true;
  }
  if (w->preparation.submit) {
    if (!j->preparation_ticket) {
      uint64_t ticket = 0;
      lie_status rc = w->preparation.submit(j->sequence, j->prompt,
                                             j->fed + add, &ticket, error);
      if (rc == LIE_RESOURCE_LIMIT && w->preparation_outstanding)
        return false;
      if (rc != LIE_OK || !ticket) {
        if (!error->message[0])
          snprintf(error->message, sizeof(error->message),
                   "prefill_preparation_submit_failed");
        lie_worker_poison(w, error);
        lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
        return true;
      }
      j->preparation_ticket = ticket;
      j->preparation_count = add;
      ++w->preparation_outstanding;
      w->preparation_progress_needed = true;
      return true;
    }
    add = j->preparation_count;
    bool ready = false;
    lie_status rc = w->preparation.ready(w->model,
                                         j->preparation_ticket, &ready, error);
    if (rc == LIE_OK && !ready)
      return false;
    if (rc == LIE_OK && w->preparation.lookahead &&
        !atomic_load(&j->cancel)) {
      size_t next = j->fed + add;
      size_t ahead = prefill_lookahead(w, j, next);
      if (ahead) {
        lie_error hint_error = {0};
        lie_status hint = w->preparation.lookahead(
            j->sequence, j->preparation_ticket, j->prompt,
            next + ahead, &hint_error);
        if (hint == LIE_OK) {
          ++w->preparation_outstanding;
          w->preparation_progress_needed = true;
        } else if (hint != LIE_RESOURCE_LIMIT) {
          rc = hint;
          *error = hint_error;
        }
      }
    }
    if (rc == LIE_OK)
      rc = w->preparation.bind(j->sequence, j->preparation_ticket, error);
    if (rc != LIE_OK) {
      if (!error->message[0])
        snprintf(error->message, sizeof(error->message),
                 "prefill_preparation_bind_failed");
      lie_error released = {0};
      if (lie_core_preparation_release(j, &released) != LIE_OK) {
        if (rc == LIE_CANCELLED && !error->message[0])
          snprintf(error->message, sizeof(error->message), "cancelled");
        lie_core_append_lifecycle_error(error, &released,
                                        "preparation release",
                                        "prefill_preparation_release_failed");
        rc = LIE_BACKEND_FAILED;
      }
      if (rc != LIE_CANCELLED)
        lie_worker_poison(w, error);
      lie_core_finish_job(w, index,
                          rc == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                              : LIE_FINISH_BACKEND,
                          error->message);
      return true;
    }
  }
  lie_core_prefill_execute(w, j, index, add, error);
  return true;
}
