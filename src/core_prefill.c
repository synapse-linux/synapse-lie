/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "diagnostics.h"
#include "throughput.h"
#include <stdio.h>
#include <stdlib.h>

static void begin_call(lie_core *w, lie_job *j, bool prefill) {
    pthread_mutex_lock(&w->gate);
    if (w->dispatch) abort();
    w->dispatch=j; j->executing=true;
    w->info.executor_phase=prefill?LIE_EXECUTOR_PREFILL:LIE_EXECUTOR_DECODE;
    if (prefill) ++w->info.prefill_started;
    else ++w->info.decode_started;
    pthread_mutex_unlock(&w->gate);
}
static void record_call(lie_job *j, bool prefill, bool started_ok, uint64_t started,
                        unsigned requested_input,unsigned completed_input,lie_status status) {
    /* Read before taking the metadata gate: gate, token rendering, flow credit
     * stalls and other sessions are not part of these executor-call durations. */
    uint64_t ended=0; bool ended_ok=lie_worker_clock_ns(&ended);
    pthread_mutex_lock(&j->gate);
    uint64_t *total=prefill?&j->info.prefill_ns:&j->info.decode_ns;
    if (!started_ok || !ended_ok || ended<started || ended-started>UINT64_MAX-*total)
        j->info.timing_valid=false;
    else *total+=ended-started;
    if (prefill) { ++j->info.prefill_calls; j->info.prefill_tokens+=completed_input; }
    else ++j->info.decode_calls;
    pthread_mutex_unlock(&j->gate);
    lie_core *w=j->owner;
    pthread_mutex_lock(&w->gate);
    if (w->dispatch!=j) abort();
    if (prefill) ++w->info.prefill_returned;
    else ++w->info.decode_returned;
    lie_throughput_record(prefill?&w->throughput.prefill:&w->throughput.decode,
                          completed_input,
                          started_ok&&ended_ok&&ended>=started?ended-started:0,
                          started_ok&&ended_ok&&ended>=started,status!=LIE_OK);
    if (w->diagnostics.enabled && prefill) {
        lie_diagnostics_info *d=&w->diagnostics;
        bool valid=started_ok&&ended_ok&&ended>=started;
        uint64_t duration=valid?ended-started:0;
        /* Completed_input is authoritative on success; failed calls retain
         * duration with zero accepted tokens in their intended size bucket. */
        unsigned count=requested_input;
        unsigned bucket=count<=32?0:count<=128?1:count<=512?2:3;
        lie_throughput_record(&d->prefill,completed_input,duration,valid,status!=LIE_OK);
        lie_throughput_record(&d->prefill_sizes[bucket],completed_input,duration,valid,status!=LIE_OK);
        lie_throughput_record(&d->prefill_shapes[count==j->prefill.chunk_tokens?0:1],
                             completed_input,duration,valid,status!=LIE_OK);
        d->last_prefill_job=j->trace_id;
        d->last_prefill_tokens=count;d->last_prefill_context=(uint32_t)j->fed;
        d->last_prefill_cached=j->info.cached_tokens;d->last_prefill_chunk=j->prefill.chunk_tokens;
        if(!valid)d->valid=false;
    }
    lie_worker_trace_job_locked(w,j,prefill?LIE_TRACE_PREFILL_END:LIE_TRACE_DECODE_END,status,
                      j->position+completed_input,completed_input,
                      started_ok&&ended_ok&&ended>=started?ended-started:0,
                      started_ok&&ended_ok&&ended>=started);
    w->dispatch=NULL; j->executing=false; w->info.executor_phase=LIE_EXECUTOR_IDLE;
    pthread_mutex_unlock(&w->gate);
}
static lie_status dispatch_prefill_call(lie_core *w, lie_job *j, size_t add,
                                       lie_error *error) {
  begin_call(w, j, true);
  pthread_mutex_lock(&w->gate);
  lie_worker_trace_job_locked(w, j, LIE_TRACE_PREFILL_BEGIN, LIE_OK,
                              j->position, (uint32_t)add, 0, true);
  pthread_mutex_unlock(&w->gate);

  uint64_t started = 0;
  bool started_ok = lie_worker_clock_ns(&started);
  lie_status rc =
      lie_sequence_prefill(j->sequence, j->prompt, j->fed + add, error);
  record_call(j, true, started_ok, started, (unsigned)add,
              rc == LIE_OK ? (unsigned)add : 0, rc);
  lie_worker_publish_attention_dispatch(w);
  return rc;
}

static void complete_prefill_call(lie_core *w, lie_job *j, size_t index,
                                  size_t add, lie_status rc, lie_error *error) {
  if (rc != LIE_OK) {
    if (rc != LIE_CANCELLED) {
      if (!error->message[0])
        snprintf(error->message, sizeof(error->message),
                 "executor_prefill_failed");
      lie_worker_poison(w, error);
    }
    lie_core_finish_job(w, index,
                        rc == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                            : LIE_FINISH_BACKEND,
                        error->message);
    return;
  }

  j->fed += add;
  j->position = (uint32_t)j->fed;
  rc = lie_worker_steering_refresh(j, error);
  if (rc != LIE_OK) {
    lie_worker_poison(w, error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
    return;
  }
  bool cold = !j->capture_checked && j->checkpoint &&
              j->fed == j->checkpoint;
  bool continued = j->next_continued && j->fed == j->next_continued;
  /* Preserve a repeatable input frontier before decode extends the
   * recurrent state beyond it. No rewind or additional prefill. */
  bool prompt = w->options.cache_policy.enabled && j->fed == j->tokens;
  if (continued)
    j->next_continued += lie_cache_continued_step(&w->options.cache_policy);
  if ((w->options.prefix_cache_bytes || w->store) &&
      (cold || continued || prompt) &&
      (!w->options.cache_policy.enabled ||
       j->fed >= w->options.cache_policy.min_tokens)) {
    if (cold)
      j->capture_checked = true;
    lie_store_info store;
    lie_store_snapshot(w->store, &store);
    if (store.pending)
      j->capture_pending = cold ? LIE_CACHE_COLD : LIE_CACHE_CONTINUED;
    else
      rc = lie_core_cache_step(w, j, false,
                               cold ? LIE_CACHE_COLD : LIE_CACHE_CONTINUED,
                               error);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED)
        lie_worker_poison(w, error);
      lie_core_finish_job(w, index,
                          rc == LIE_CANCELLED ? LIE_FINISH_CANCEL
                                              : LIE_FINISH_BACKEND,
                          error->message);
    }
  }
}

/* Called only for a prepared job with remaining input, by the worker owner. */
bool lie_core_prefill_step(lie_core *w, lie_job *j, size_t index,
                           lie_error *error) {
  size_t add = j->tokens - j->fed;
  if (add > j->prefill.chunk_tokens)
    add = j->prefill.chunk_tokens;
  uint64_t boundary = lie_worker_steering_boundary(j);
  if (boundary - j->fed < add)
    add = (size_t)(boundary - j->fed);
  if (w->options.cache_policy.enabled) {
    if (j->checkpoint > j->fed && j->checkpoint - j->fed < add)
      add = j->checkpoint - j->fed;
    if (j->next_continued > j->fed && j->next_continued - j->fed < add)
      add = j->next_continued - j->fed;
  }
  lie_status rc = dispatch_prefill_call(w, j, add, error);
  complete_prefill_call(w, j, index, add, rc, error);
  return true;
}
