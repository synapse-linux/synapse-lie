/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "diagnostics.h"
#include "throughput.h"
#include "core_expert_stream.h"
#include <stdio.h>
#include <stdlib.h>

/* Optional synchronous provider hint. Only the owner knows whether restore
 * actually missed and the job holds the cold interval. Never carry the hint
 * across calls, even if the provider refuses the first chunk. */
extern void lie_sequence_isolated_prefill(lie_sequence *, bool) __attribute__((weak));

static bool isolated_first_chunk(const lie_core *w, const lie_job *j) {
    return w->cold_prefill_owner == j && !j->fed && !j->replay_until &&
           !j->explicit_checkpoint && !j->resume_checkpoint && !j->info.cached_tokens &&
           !w->options.live_session_cache && !w->options.prefix_cache_bytes && !w->store &&
           !j->request.image_count && !j->schedule && !w->steering_path;
}

static void begin_prefill_call(lie_core *w, lie_job *j) {
    pthread_mutex_lock(&w->gate);
    if (w->dispatch) abort();
    if (!w->execution)
        w->dispatch = j;
    j->executing = true;
    w->info.executor_phase=j->replay_until>j->fed ? LIE_EXECUTOR_RESTORE : LIE_EXECUTOR_PREFILL;
    ++w->info.prefill_started;
    pthread_mutex_unlock(&w->gate);
}
static void record_prefill_call(lie_job *j, bool started_ok, uint64_t started,
                        unsigned requested_input,unsigned completed_input,lie_status status) {
    /* Read before taking the metadata gate: gate, token rendering, flow credit
     * stalls and other sessions are not part of these executor-call durations. */
    uint64_t ended=0; bool ended_ok=lie_worker_clock_ns(&ended);
    bool prepared = j->preparation_timed || j->preparation_ticket != 0;
    if (prepared)
        lie_core_preparation_end(j, status, completed_input, ended, ended_ok);
    pthread_mutex_lock(&j->gate);
    bool replay=j->replay_until>j->fed;
    uint64_t *total=replay?&j->info.checkpoint_replay_ns:&j->info.prefill_ns;
    if (!prepared && (!started_ok || !ended_ok || ended<started || ended-started>UINT64_MAX-*total))
        j->info.timing_valid=false;
    else if (!prepared) *total+=ended-started;
    if (replay) {
        ++j->info.checkpoint_replay_calls;
        j->info.checkpoint_replayed_tokens+=completed_input;
    } else {
        ++j->info.prefill_calls;
        j->info.prefill_tokens+=completed_input;
    }
    pthread_mutex_unlock(&j->gate);
    lie_core *w=j->owner;
    pthread_mutex_lock(&w->gate);
    if (!w->execution && w->dispatch!=j) abort();
    ++w->info.prefill_returned;
    if (!prepared) lie_throughput_record(&w->throughput.prefill,
                          completed_input,
                          started_ok&&ended_ok&&ended>=started?ended-started:0,
                          started_ok&&ended_ok&&ended>=started,status!=LIE_OK);
    if (w->diagnostics.enabled) {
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
        if(w->execution) {
            /* These optional size/gap diagnostics assume serial synchronous
             * service; do not present overlapping region wall time as that. */
            d->valid=false;d->prefill.valid=false;d->prefill.scope=LIE_TIMING_PREPARED_PHASES;
            d->prefill_sizes[bucket].valid=false;d->prefill_shapes[count==j->prefill.chunk_tokens?0:1].valid=false;
        }
    }
    lie_worker_trace_job_locked(w,j,LIE_TRACE_PREFILL_END,status,
                      j->position+completed_input,completed_input,
                      started_ok&&ended_ok&&ended>=started?ended-started:0,
                      started_ok&&ended_ok&&ended>=started);
    w->dispatch=NULL; j->executing=false; w->info.executor_phase=LIE_EXECUTOR_IDLE;
    pthread_mutex_unlock(&w->gate);
}
static lie_status dispatch_prefill_call(lie_core *w, lie_job *j, size_t add,
                                       lie_error *error) {
  begin_prefill_call(w, j);
  pthread_mutex_lock(&w->gate);
  lie_worker_trace_job_locked(w, j, LIE_TRACE_PREFILL_BEGIN, LIE_OK,
                              j->position, (uint32_t)add, 0, true);
  pthread_mutex_unlock(&w->gate);

  uint64_t started = 0;
  bool started_ok = lie_worker_clock_ns(&started);
  const bool isolated = lie_sequence_isolated_prefill && isolated_first_chunk(w, j);
  if (isolated) lie_sequence_isolated_prefill(j->sequence, true);
  lie_status rc =
      lie_sequence_prefill(j->sequence, j->prompt, j->fed + add, error);
  if (isolated) lie_sequence_isolated_prefill(j->sequence, false);
  record_prefill_call(j, started_ok, started, (unsigned)add,
              rc == LIE_OK ? (unsigned)add : 0, rc);
  lie_error release_error = {0};
  if (lie_core_preparation_release(j, rc, &release_error) != LIE_OK) {
    if (rc == LIE_CANCELLED && !error->message[0])
      snprintf(error->message, sizeof(error->message), "cancelled");
    lie_core_append_lifecycle_error(error, &release_error,
                                    "preparation release",
                                    "prefill_preparation_release_failed");
    rc = LIE_BACKEND_FAILED;
  }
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

  bool replay=j->replay_until>j->fed;
  j->fed += add;
  j->position = (uint32_t)j->fed;
  if (replay && j->fed == j->replay_until) {
    j->replay_until=0;
    lie_core_checkpoint_release(&j->resume_checkpoint);
    lie_core_checkpoint_prefill_begin(j);
  }
  rc = lie_core_steering_refresh(j, error);
  if (rc != LIE_OK) {
    lie_worker_poison(w, error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error->message);
    return;
  }
  if (j->explicit_checkpoint) {
    rc=lie_core_checkpoint_capture(w,j,error);
    if (rc!=LIE_OK) {
      if (rc!=LIE_CANCELLED) lie_worker_poison(w,error);
      lie_core_finish_job(w,index,rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_BACKEND,error->message);
      return;
    }
    if (w->cold_prefill_owner == j && j->fed == j->tokens) {
      pthread_mutex_lock(&w->gate);
      lie_core_schedule_release_cold_locked(w, j, LIE_OK);
      pthread_mutex_unlock(&w->gate);
    }
    return;
  }
  bool cold = !j->capture_checked && j->checkpoint &&
              j->fed == j->checkpoint;
  bool continued = j->next_continued && j->fed == j->next_continued;
  /* The stable prefix survives later captures under pressure. Also retain
   * the complete prompt when both fit, for exact repeated requests. The cache
   * step protects the earlier state before admitting that optional snapshot;
   * neither frontier needs a rewind or repeated model input. */
  bool prompt = w->options.cache_policy.enabled &&
                ((j->prompt_cache_frontier && j->fed == j->prompt_cache_frontier) ||
                 j->fed == j->tokens);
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
      return;
    }
  }
  if (w->cold_prefill_owner == j && j->fed == j->tokens) {
    pthread_mutex_lock(&w->gate);
    lie_core_schedule_release_cold_locked(w, j, LIE_OK);
    pthread_mutex_unlock(&w->gate);
  }
}

static bool stream_prefill_call(lie_core *w,lie_job *j,size_t index,size_t add,lie_error *e) {
  if(!j->execution_ticket) {
    if(!j->preparation_timed && w->prefill_clock.serial==UINT64_MAX) {
      snprintf(e->message,sizeof(e->message),"prefill_execution_identity_exhausted");
      complete_prefill_call(w,j,index,add,LIE_BACKEND_FAILED,e);return true;
    }
    lie_region_call call={.phase=LIE_REGION_PREFILL,.rows=1,.sequences={j->sequence},
        .prefix=j->prompt,.prefix_count=j->fed+add};
    j->execution_clock_valid=lie_worker_clock_ns(&j->execution_started);
    lie_status rc=lie_core_execution_begin(w->execution,&call,&j->execution_ticket,e);
    if(rc==LIE_RESOURCE_LIMIT && !j->execution_ticket)return false;
    if(!j->execution_ticket) {complete_prefill_call(w,j,index,add,rc,e);return true;}
    j->execution_add=add;begin_prefill_call(w,j);
    if(!j->preparation_timed) {
      if(!lie_work_clock_begin(&w->prefill_clock,j->execution_started,j->execution_clock_valid,
            &j->preparation_clock))abort();
      j->preparation_timed=true;
      pthread_mutex_lock(&w->gate);w->throughput.prefill.active=w->prefill_clock.info.active;pthread_mutex_unlock(&w->gate);
    }
    pthread_mutex_lock(&j->gate);j->info.prefill_timing_scope=LIE_TIMING_PREPARED_PHASES;pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    lie_worker_trace_job_locked(w,j,LIE_TRACE_PREFILL_BEGIN,LIE_OK,j->position,(uint32_t)add,0,true);
    pthread_mutex_unlock(&w->gate);
    if(rc!=LIE_OK)lie_worker_poison(w,e);
    return true;
  }
  if(atomic_load(&j->cancel)||atomic_load(&w->stop))
    (void)lie_core_execution_cancel(w->execution,j->execution_ticket,e);
  uint32_t done=0,changed=0;lie_region_result result={0};
  lie_status rc=lie_core_execution_step(w->execution,j->execution_ticket,&done,&changed,&result,e);
  if(rc!=LIE_OK)lie_worker_poison(w,e);
  if(!done)return changed!=0;
  add=j->execution_add;j->execution_ticket=0;
  if(rc==LIE_OK)rc=result.status;
  if(rc==LIE_OK && result.position!=j->fed+add) {
    snprintf(e->message,sizeof(e->message),"invalid_region_prefill_frontier");rc=LIE_BACKEND_FAILED;
  }
  record_prefill_call(j,j->execution_clock_valid,j->execution_started,(unsigned)add,rc==LIE_OK?(unsigned)add:0,rc);
  lie_error release={0};
  if(lie_core_preparation_release(j,rc,&release)!=LIE_OK) {
    lie_core_append_lifecycle_error(e,&release,"preparation release","prefill_preparation_release_failed");rc=LIE_BACKEND_FAILED;
  }
  lie_worker_publish_attention_dispatch(w);lie_core_expert_stream_publish(w);
  complete_prefill_call(w,j,index,add,rc,e);return true;
}
bool lie_core_prefill_execute(lie_core *w, lie_job *j, size_t index,
                              size_t add, lie_error *error) {
  if(w->execution)return stream_prefill_call(w,j,index,add,error);
  lie_status rc = dispatch_prefill_call(w, j, add, error);
  complete_prefill_call(w, j, index, add, rc, error);return true;
}
