/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <stdlib.h>

static atomic_uint_fast64_t preparation_domain=1;
bool lie_core_preparation_clock_init(lie_work_clock *clock) {
    uint_fast64_t domain=atomic_load(&preparation_domain);
    while (domain && domain<UINT64_MAX) {
        if (atomic_compare_exchange_weak(&preparation_domain,&domain,domain+1))
            return lie_work_clock_init(clock,domain);
    }
    return false;
}
/* Retires one prepared-phase cohort ticket. Only whole overlapping cohorts
 * publish; a partial cohort keeps its active union uncredited. */
void lie_core_preparation_end(lie_job *j, lie_status status, uint64_t units,
                              uint64_t now, bool valid) {
    if (!j->preparation_timed) return;
    lie_core *w=j->owner;
    lie_work_elapsed elapsed;
    lie_work_outcome outcome=status==LIE_OK?LIE_WORK_COMPLETE:
        status==LIE_CANCELLED?LIE_WORK_CANCELLED:LIE_WORK_FAILED;
    if (!lie_work_clock_end(&w->prefill_clock,j->preparation_clock,now,valid,
                            outcome,units,&elapsed)) abort();
    j->preparation_timed=false;
    pthread_mutex_lock(&j->gate);
    j->info.prefill_timing_scope=LIE_TIMING_PREPARED_PHASES;
    uint64_t *duration=j->replay_until>j->fed ?
        &j->info.checkpoint_replay_ns : &j->info.prefill_ns;
    if (!elapsed.valid || elapsed.elapsed_ns>UINT64_MAX-*duration)
        j->info.timing_valid=false;
    else *duration+=elapsed.elapsed_ns;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    const lie_work_clock_info *i=&w->prefill_clock.info;
    w->throughput.prefill.active=i->active;
    /* Only publish whole overlapping cohorts. Neither a sum of request
     * timers nor partial time with fully credited tokens is a valid rate. */
    if (!i->active) {
        const lie_work_clock_info *old=&w->prefill_published;
        lie_throughput_record_many(&w->throughput.prefill,i->completed-old->completed,
            i->units-old->units,i->union_ns-old->union_ns,i->valid,
            i->failed-old->failed+i->cancelled-old->cancelled);
        w->prefill_published=*i;
    }
    pthread_mutex_unlock(&w->gate);
}

void lie_core_preparation_collect(lie_core *w) {
  if (!w->preparation_progress_needed)
    return;
  w->preparation_progress_needed = false;
  if (!w->preparation.progress)
    return;
  lie_error error = {0};
  lie_status rc = LIE_OK;
  if (w->preparation_outstanding)
    rc = w->preparation.progress(w->model,
                                  &w->preparation_outstanding, &error);
  if (rc != LIE_OK) {
    if (!error.message[0])
      snprintf(error.message, sizeof(error.message),
               "prefill_preparation_progress_failed");
    lie_worker_poison(w, &error);
  }
  if (w->preparation.snapshot) {
    lie_preparation_info info;
    lie_preparation_info_init(&info);
    rc = w->preparation.snapshot(w->model, &info, &error);
    if (rc != LIE_OK || info.abi_version != LIE_PREPARATION_INFO_ABI ||
        info.struct_bytes != sizeof(info)) {
      if (!error.message[0])
        snprintf(error.message, sizeof(error.message),
                 "invalid preparation accounting snapshot");
      lie_worker_poison(w, &error);
    } else {
      pthread_mutex_lock(&w->gate);
      w->preparation_info = info;
      pthread_mutex_unlock(&w->gate);
    }
  }
}

lie_status lie_core_preparation_release(lie_job *j, lie_status status, lie_error *error) {
  if (!j->preparation_ticket)
    return LIE_OK;
  if (j->preparation_timed) {
    uint64_t now = 0;
    bool valid = lie_worker_clock_ns(&now);
    lie_core_preparation_end(j, status, 0, now, valid);
  }
  lie_core *w = j->owner;
  lie_status rc = w->preparation.release(w->model, j->preparation_ticket,
                                         error);
  /* The provider detaches borrowed input even on failure; only its progress
   * callback may retain independently owned I/O. A partially retired ticket
   * must not be sent to release again by cancellation or job retirement. */
  j->preparation_ticket = 0;
  j->preparation_count = 0;j->preparation_bound=false;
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
  if (j->replay_until > fed && j->replay_until - fed < add)
    add = j->replay_until - fed;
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
  if (!add || (j->replay_until && next == j->replay_until) ||
      (w->options.cache_policy.enabled &&
               (next == j->checkpoint || next == j->next_continued ||
                next == j->prompt_cache_frontier)))
    return 0;
  pthread_mutex_lock(&w->gate);
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    const lie_job *peer = w->jobs[i];
    if (!peer || peer == j || atomic_load(&peer->cancel))
      continue;
    if (w->cold_prefill_owner == j && !lie_core_can_run_beside_cold_owner(peer))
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

static void hint_next_chunk(lie_core *w, lie_job *j, size_t add,
                            lie_status *rc, lie_error *error) {
  if (*rc != LIE_OK || !w->preparation.lookahead || atomic_load(&j->cancel))
    return;
  size_t next = j->fed + add;
  size_t ahead = prefill_lookahead(w, j, next);
  if (!ahead)
    return;
  lie_error hint_error = {0};
  lie_status hint = w->preparation.lookahead(
      j->sequence, j->preparation_ticket, j->prompt,
      next + ahead, &hint_error);
  if (hint == LIE_OK) {
    ++w->preparation_outstanding;
    w->preparation_progress_needed = true;
  } else if (hint != LIE_RESOURCE_LIMIT) {
    *rc = hint;
    *error = hint_error;
  }
}

static bool bind_and_prefill(lie_core *w, lie_job *j, size_t index,
                             size_t add, bool pending, lie_error *error) {
  lie_status rc = LIE_OK;
  hint_next_chunk(w, j, add, &rc, error);
  if (rc == LIE_OK) {
    lie_status (*bind)(lie_sequence *, uint64_t, lie_error *) =
        pending ? w->preparation.bind_pending : w->preparation.bind;
    rc = bind(j->sequence, j->preparation_ticket, error);
    j->preparation_bound = rc == LIE_OK;
  }
  if (rc != LIE_OK) {
    if (!error->message[0])
      snprintf(error->message, sizeof(error->message),
               "prefill_preparation_bind_failed");
    lie_error released = {0};
    if (lie_core_preparation_release(j, rc, &released) != LIE_OK) {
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
  return lie_core_prefill_execute(w, j, index, add, error);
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
  if(j->preparation_bound)add=j->preparation_count;
  if (w->preparation.submit && !j->preparation_bound) {
    if (!j->preparation_ticket) {
      if (w->prefill_clock.serial == UINT64_MAX) {
        snprintf(error->message, sizeof(error->message),
                 "prefill_preparation_identity_exhausted");
        lie_worker_poison(w, error);
        lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
        return true;
      }
      uint64_t start = 0, ticket = 0;
      bool valid = lie_worker_clock_ns(&start);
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
      if (!lie_work_clock_begin(&w->prefill_clock, start, valid,
                                &j->preparation_clock)) abort();
      j->preparation_timed = true;
      pthread_mutex_lock(&w->gate);
      w->throughput.prefill.active = w->prefill_clock.info.active;
      pthread_mutex_unlock(&w->gate);
      w->preparation_progress_needed = true;
      if (w->preparation.bind_pending)
        return bind_and_prefill(w, j, index, add, true, error);
      return true;
    }
    add = j->preparation_count;
    bool ready = false;
    lie_status rc = w->preparation.ready(w->model,
                                         j->preparation_ticket, &ready, error);
    if (rc == LIE_OK && !ready)
      return false;
    if (rc != LIE_OK) {
      if (!error->message[0])
        snprintf(error->message, sizeof(error->message),
                 "prefill_preparation_bind_failed");
      lie_error released = {0};
      if (lie_core_preparation_release(j, rc, &released) != LIE_OK) {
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
    return bind_and_prefill(w, j, index, add, false, error);
  }
  return lie_core_prefill_execute(w, j, index, add, error);
}
