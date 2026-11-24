/* SPDX-License-Identifier: MIT */
#include "core_decode_internal.h"
#include "diagnostics.h"
#include "throughput.h"
#include "core_sampling_observer.h"
#include <stdio.h>

/* Called only by the worker owner; no scheduler, thread or job-slot owner here. */
static void trace_batch_locked(lie_core *w,const lie_inference_row *rows,
                                const size_t *indices,size_t n,lie_trace_kind kind,
                                lie_status status,uint64_t duration,bool valid) {
    if(!w->scheduler.info.trace_enabled)return;
    lie_schedule_event event;lie_schedule_event_init(&event);
    event.kind=kind;event.status=status;event.duration_ns=duration;
    event.clock_valid=lie_worker_clock_ns(&event.timestamp_ns)&&valid;
    for(size_t i=0;i<n;++i)if(rows[i].selected){
        unsigned k=event.rows++;event.jobs[k]=w->jobs[indices[i]]->trace_id;
        bool completed=kind==LIE_TRACE_DECODE_END;
        event.outcomes[k]=completed?(status==LIE_OK?rows[i].outcome.status:status):LIE_OK;
        bool confirmed=completed&&status==LIE_OK&&rows[i].outcome.status==LIE_OK;
        event.positions[k]=confirmed?
            rows[i].outcome.result.position:rows[i].position;
        event.tokens[k]=completed?(confirmed?
            rows[i].outcome.result.emitted:0):(uint32_t)rows[i].reservation.tokens;
    }
    lie_scheduler_record(&w->scheduler,&event);
}

/* The owner keeps every selected row marked executing through the one
 * numerical call and records timing before output validation begins. */
lie_status lie_core_setup_decode_batch(lie_core *w, lie_inference_row *rows,
                                        const size_t *indices, size_t n,
                                        const lie_core_owner_view *wi,
                                        bool *forced_rows, lie_error *error) {
  lie_status rc = LIE_OK;
  for (size_t i = 0; i < n && rc == LIE_OK; ++i) {
    if (rows[i].selected) {
      lie_job *j = w->jobs[indices[i]];
      if (j->forcing_reasoning) {
        if (j->reasoning_close_offset >= j->reasoning_close_count) {
          rc = LIE_BACKEND_FAILED;
          snprintf(error->message, sizeof(error->message), "reasoning_close_did_not_close_frame");
        } else
          rc = lie_sequence_force_next_token(j->sequence,
              j->reasoning_close[j->reasoning_close_offset], error);
        if (rc != LIE_OK) break;
        forced_rows[i] = true;
      }
      if (j->request.generation.logprobs) {
        size_t needed = 0;
        rc = lie_sequence_sampling_logits(j->sequence, j->reporting_logits,
                                          wi->vocab_tokens, &needed,
                                          error);
        if (rc == LIE_OK &&
            (needed != wi->vocab_tokens ||
             !lie_logprob_row(j->reporting_logits, needed,
                              j->request.generation.top_logprobs,
                              j->scores + j->info.output_tokens))) {
          rc = LIE_BACKEND_FAILED;
          snprintf(error->message, sizeof(error->message),
                   "invalid_target_reporting_logits");
        }
      }
    }
  }
  /* Setup failed before lie_inference_run: no executor call or per-row
   * duration exists to publish. The caller retires the prepared batch. */
  return rc;
}
void lie_core_begin_decode_batch(lie_core *w,lie_inference_row *rows,const size_t *indices,
                                 size_t n,const lie_inference_batch *batch) {
  pthread_mutex_lock(&w->gate);
  w->info.executor_phase = LIE_EXECUTOR_DECODE;
  ++w->info.decode_started;
  if (batch->selected > 1) {
    ++w->info.decode_batches;
    w->info.decode_batch_rows += batch->selected;
  } else
    ++w->info.decode_single_calls;
  for (size_t i = 0; i < n; ++i)
    if (rows[i].selected)
      w->jobs[indices[i]]->executing = true;
  lie_scheduler_count(&w->scheduler,&w->scheduler.info.decode_dispatches);
  trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_BEGIN,LIE_OK,0,true);
  pthread_mutex_unlock(&w->gate);
}

void lie_core_end_decode_batch(lie_core *w, lie_inference_row *rows, const size_t *indices,
                               size_t n, lie_status rc, uint64_t started, bool a) {
  uint64_t ended = 0;
  bool b = lie_worker_clock_ns(&ended);
  /* A shared call's duration is attributed to every participating row.
   * These per-request durations overlap; never sum them as GPU elapsed. */
  for (size_t i = 0; i < n; ++i)
    if (rows[i].selected) {
      lie_job *j = w->jobs[indices[i]];
      pthread_mutex_lock(&j->gate);
      ++j->info.decode_calls;
      if (!a || !b || ended < started ||
          ended - started > UINT64_MAX - j->info.decode_ns)
        j->info.timing_valid = false;
        else
        j->info.decode_ns += ended - started;
      pthread_mutex_unlock(&j->gate);
    }
  pthread_mutex_lock(&w->gate);
  ++w->info.decode_returned;
  {
    uint64_t tokens=0;bool failed=rc!=LIE_OK;
    for(size_t i=0;i<n;++i)if(rows[i].selected){
      if(rc==LIE_OK&&rows[i].outcome.status==LIE_OK)
        tokens+=rows[i].outcome.result.emitted;
      else failed=true;
    }
    lie_throughput_record(&w->throughput.decode,tokens,
                         a&&b&&ended>=started?ended-started:0,
                         a&&b&&ended>=started,failed);
    if(w->diagnostics.enabled){
      lie_diagnostics_info *d=&w->diagnostics;
      bool valid=a&&b&&ended>=started;
      uint64_t service=lie_diagnostics_service(d);
      for(size_t i=0;i<n;++i)if(rows[i].selected){
        lie_job *j=w->jobs[indices[i]];
        if(j->diagnostic_decode_end){
          if(!valid||started<j->diagnostic_decode_end||service<j->diagnostic_service_end)d->valid=false;
          else {
            lie_diagnostics_add(d,&d->decode_gaps,1);
            lie_diagnostics_add(d,&d->decode_gap_ns,started-j->diagnostic_decode_end);
            lie_diagnostics_add(d,&d->gap_other_service_ns,service-j->diagnostic_service_end);
          }
        }
      }
      lie_throughput_record(&d->decode,tokens,valid?ended-started:0,valid,failed);
      service=lie_diagnostics_service(d);
      for(size_t i=0;i<n;++i)if(rows[i].selected){
        lie_job *j=w->jobs[indices[i]];
        j->diagnostic_decode_end=valid?ended:0;j->diagnostic_service_end=service;
      }
      if(!valid)d->valid=false;
      if(w->execution) {d->valid=false;d->decode.valid=false;d->decode.scope=LIE_TIMING_PREPARED_PHASES;}
    }
  }
  trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_END,rc,
                     a&&b&&ended>=started?ended-started:0,a&&b&&ended>=started);
  w->info.executor_phase = LIE_EXECUTOR_IDLE;
  for (size_t i = 0; i < n; ++i)
    if (rows[i].selected)
      w->jobs[indices[i]]->executing = false;
  pthread_mutex_unlock(&w->gate);
}
lie_status lie_core_dispatch_decode_batch(lie_core *w,lie_inference_row *rows,
    const size_t *indices,size_t n,lie_inference_batch *batch,const lie_core_owner_view *wi,
    bool *forced_rows,lie_error *error) {
  lie_status rc=lie_core_setup_decode_batch(w,rows,indices,n,wi,forced_rows,error);
  if(rc!=LIE_OK)return rc;
  lie_core_begin_decode_batch(w,rows,indices,n,batch);
  uint64_t started=0;bool valid=lie_worker_clock_ns(&started);
  rc = w->sampling_observer.observe
           ? lie_core_run_sampling_observed(w, rows, indices, n, batch,
                                             forced_rows, error)
           : lie_inference_run(batch, error);
  lie_core_end_decode_batch(w,rows,indices,n,rc,started,valid);
  return rc;
}
