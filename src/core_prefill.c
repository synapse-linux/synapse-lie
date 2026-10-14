/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "diagnostics.h"
#include "throughput.h"
#include <stdatomic.h>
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
    if (!elapsed.valid || elapsed.elapsed_ns>UINT64_MAX-j->info.prefill_ns)
        j->info.timing_valid=false;
    else j->info.prefill_ns+=elapsed.elapsed_ns;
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
lie_status lie_core_preparation_release(lie_job *j, lie_status status, lie_error *error) {
    if (!j->preparation_ticket) return LIE_OK;
    if (j->preparation_timed) {
        uint64_t now=0;bool valid=lie_worker_clock_ns(&now);
        lie_core_preparation_end(j,status,0,now,valid);
    }
    lie_core *w=j->owner;
    lie_status rc=w->preparation.release(w->model,j->preparation_ticket,error);
    j->preparation_ticket=0;
    j->preparation_count=0;
    return rc;
}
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
    bool prepared=prefill&&j->preparation_ticket;
    if (prepared) lie_core_preparation_end(j,status,completed_input,ended,ended_ok);
    pthread_mutex_lock(&j->gate);
    uint64_t *total=prefill?&j->info.prefill_ns:&j->info.decode_ns;
    if (!prepared && (!started_ok || !ended_ok || ended<started || ended-started>UINT64_MAX-*total))
        j->info.timing_valid=false;
    else if (!prepared) *total+=ended-started;
    if (prefill) { ++j->info.prefill_calls; j->info.prefill_tokens+=completed_input; }
    else ++j->info.decode_calls;
    pthread_mutex_unlock(&j->gate);
    lie_core *w=j->owner;
    pthread_mutex_lock(&w->gate);
    if (w->dispatch!=j) abort();
    if (prefill) ++w->info.prefill_returned;
    else ++w->info.decode_returned;
    if (!prepared) lie_throughput_record(prefill?&w->throughput.prefill:&w->throughput.decode,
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
/* Bounded one-chunk hint width; zero when any current demand outranks it. */
static size_t prefill_lookahead(lie_core *w, const lie_job *j, size_t next) {
    size_t add = j->tokens - next;
    if (!add) return 0;
    if (add > j->prefill.chunk_tokens) add = j->prefill.chunk_tokens;
    uint64_t boundary=lie_worker_steering_boundary(j);
    if (boundary<=next) return 0;
    if (boundary-next<add) add=(size_t)(boundary-next);
    if (w->options.cache_policy.enabled) {
        if (j->checkpoint>next && j->checkpoint-next<add) add=j->checkpoint-next;
        if (j->next_continued>next && j->next_continued-next<add) add=j->next_continued-next;
    }
    if (!add) return 0;
    /* Do not predict across a cache or scheduled mutation boundary. Its next
     * frontier is chosen after the corresponding owner action has completed. */
    if (w->options.cache_policy.enabled &&
        (next == j->checkpoint || next == j->next_continued)) return 0;
    pthread_mutex_lock(&w->gate);
    for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
        const lie_job *peer = w->jobs[i];
        if (!peer || peer == j || atomic_load(&peer->cancel)) continue;
        /* A current demand takes precedence over speculative I/O. Queued
         * work matters only when there is an available active sequence slot. */
        if ((!peer->sequence && w->info.active < w->options.max_active) ||
            (peer->sequence && peer->fed < peer->tokens && !peer->preparation_ticket)) {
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
    size_t add = j->tokens - j->fed;
    if (add > j->prefill.chunk_tokens)
      add = j->prefill.chunk_tokens;
    uint64_t boundary=lie_worker_steering_boundary(j);
    if(boundary-j->fed<add)add=(size_t)(boundary-j->fed);
    if (w->options.cache_policy.enabled) {
      if (j->checkpoint > j->fed && j->checkpoint - j->fed < add)
        add = j->checkpoint - j->fed;
      if (j->next_continued > j->fed && j->next_continued - j->fed < add)
        add = j->next_continued - j->fed;
    }
    if (!add) return true;
    if (w->preparation.submit) {
      if (!j->preparation_ticket) {
        if (w->prefill_clock.serial==UINT64_MAX) {
          snprintf(error->message,sizeof(error->message),"prefill_preparation_identity_exhausted");
          lie_worker_poison(w,error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error->message);return true;
        }
        uint64_t start=0,ticket=0;bool valid=lie_worker_clock_ns(&start);
        lie_status rc=w->preparation.submit(j->sequence,j->prompt,j->fed+add,&ticket,error);
        if (rc==LIE_RESOURCE_LIMIT && w->preparation_outstanding) return false;
        if (rc!=LIE_OK || !ticket) {
          if (!error->message[0]) snprintf(error->message,sizeof(error->message),"prefill_preparation_admission_failed");
          lie_worker_poison(w,error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error->message);return true;
        }
        j->preparation_ticket=ticket;j->preparation_count=add;
        ++w->preparation_outstanding;
        if (!lie_work_clock_begin(&w->prefill_clock,start,valid,&j->preparation_clock)) abort();
        j->preparation_timed=true;
        pthread_mutex_lock(&w->gate);
        w->throughput.prefill.active=w->prefill_clock.info.active;
        pthread_mutex_unlock(&w->gate);
        /* Give other ready jobs a turn even for an already cached row. */
        return true;
      }
      add=j->preparation_count;
      bool ready=false;
      lie_status rc=w->preparation.ready(w->model,j->preparation_ticket,&ready,error);
      if (rc==LIE_OK && !ready) return false;
      if (rc==LIE_OK && w->preparation.lookahead && !atomic_load(&j->cancel)) {
        size_t next=j->fed+add;
        size_t ahead=prefill_lookahead(w,j,next);
        if(ahead) {
          lie_error hint_error={0};
          lie_status hint=w->preparation.lookahead(j->sequence,j->preparation_ticket,
              j->prompt,next+ahead,&hint_error);
          if(hint==LIE_OK) ++w->preparation_outstanding;
          else if(hint!=LIE_RESOURCE_LIMIT) {rc=hint;*error=hint_error;}
        }
      }
      if (rc==LIE_OK) rc=w->preparation.bind(j->sequence,j->preparation_ticket,error);
      if (rc!=LIE_OK) {
        if (rc!=LIE_CANCELLED) lie_worker_poison(w,error);
        lie_core_finish_job(w,index,rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_BACKEND,error->message);
        return true;
      }
    }
    begin_call(w, j, true);
    pthread_mutex_lock(&w->gate);
    lie_worker_trace_job_locked(w,j,LIE_TRACE_PREFILL_BEGIN,LIE_OK,j->position,
                       (uint32_t)add,0,true);
    pthread_mutex_unlock(&w->gate);
    uint64_t started = 0;
    bool started_ok = lie_worker_clock_ns(&started);
    lie_status rc =
        lie_sequence_prefill(j->sequence, j->prompt, j->fed + add, error);
    record_call(j, true, started_ok, started, (unsigned)add,rc == LIE_OK ? (unsigned)add : 0,rc);
    lie_error release_error={0};
    if (lie_core_preparation_release(j,rc,&release_error)!=LIE_OK) {
      rc=LIE_BACKEND_FAILED;*error=release_error;
    }
    lie_worker_publish_attention_dispatch(w);
    if (rc != LIE_OK) {
      if (rc != LIE_CANCELLED) {
        if (!error->message[0])
          snprintf(error->message, sizeof(error->message),
                   "executor_prefill_failed");
        lie_worker_poison(w, error);
      }
      lie_core_finish_job(w, index,
                 rc == LIE_CANCELLED ? LIE_FINISH_CANCEL : LIE_FINISH_BACKEND,
                 error->message);
    } else {
      j->fed += add;
      j->position = (uint32_t)j->fed;
      rc=lie_worker_steering_refresh(j,error);
      if(rc!=LIE_OK){lie_worker_poison(w,error);lie_core_finish_job(w,index,LIE_FINISH_BACKEND,error->message);return true;}
      bool cold =
          !j->capture_checked && j->checkpoint && j->fed == j->checkpoint;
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
                          cold ? LIE_CACHE_COLD : LIE_CACHE_CONTINUED, error);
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
    return true;
}
