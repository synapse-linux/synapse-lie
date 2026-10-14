/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/inference.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The model owner is the sole writer. Publish once at retirement, never from
 * HTTP or the token hot path. The admission selection remains authoritative. */
static bool same_kernel_selection(const lie_kernel_plan_entry *a,
                                  const lie_kernel_plan_entry *b) {
  return a->role==b->role && a->phase==b->phase &&
         a->storage_type==b->storage_type && a->k==b->k && a->m==b->m &&
         a->experts==b->experts && a->selected_variant==b->selected_variant &&
         a->fallback_reason==b->fallback_reason &&
         a->requested==b->requested && a->compiled==b->compiled &&
         !strcmp(a->name,b->name) &&
         b->dispatch_count>=a->dispatch_count &&
         (b->observed_route_mask&a->observed_route_mask)==a->observed_route_mask;
}

static lie_status publish_kernel_dispatch(lie_core *w, lie_error *error) {
  if (!w->kernel_plan.supported || !w->model) return LIE_OK;
  lie_kernel_plan_info observed;lie_kernel_plan_info_init(&observed);
  if (lie_model_kernel_plan_snapshot(w->model,&observed,error)!=LIE_OK) {
    if (!error->message[0])
      snprintf(error->message,sizeof(error->message),
               "kernel_plan_snapshot_failed");
    return LIE_BACKEND_FAILED;
  }
  bool invalid=observed.abi_version!=LIE_KERNEL_PLAN_ABI ||
      observed.struct_bytes!=sizeof(observed) || !observed.supported ||
      observed.count!=w->kernel_plan.count ||
      observed.fingerprint!=w->kernel_plan.fingerprint ||
      !observed.provider[0] ||
      !memchr(observed.provider,0,sizeof(observed.provider)) ||
      strcmp(observed.provider,w->kernel_plan.provider);
  if (!invalid) {
    for (uint32_t i=0;i<observed.count;++i) {
      if (!observed.entries[i].name[0] ||
          !memchr(observed.entries[i].name,0,sizeof(observed.entries[i].name)) ||
          !same_kernel_selection(&w->kernel_plan.entries[i],
                                 &observed.entries[i])) {
        invalid=true;
        break;
      }
    }
  }
  if (invalid) {
    snprintf(error->message,sizeof(error->message),
             "kernel_plan_changed_after_admission");
    return LIE_BACKEND_FAILED;
  }
  pthread_mutex_lock(&w->gate);
  for (uint32_t i=0;i<observed.count;++i) {
    w->kernel_plan.entries[i].dispatch_count=observed.entries[i].dispatch_count;
    w->kernel_plan.entries[i].observed_route_mask=
        observed.entries[i].observed_route_mask;
  }
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
}

void lie_core_set_output_blocked(lie_core *w, lie_job *j, bool value) {
    if (j->output_blocked==value) return;
    j->output_blocked=value;
    pthread_mutex_lock(&w->gate);
    if (value) ++w->info.output_blocked;
    else --w->info.output_blocked;
    if (w->diagnostics.enabled) {
        uint64_t now=0; bool valid=lie_worker_clock_ns(&now);
        if (!valid) w->diagnostics.valid=false;
        if (value) j->diagnostic_blocked=valid?now:0;
        else if (j->diagnostic_blocked) {
            if (!valid || now<j->diagnostic_blocked) w->diagnostics.valid=false;
            else {
                lie_diagnostics_add(&w->diagnostics,&w->diagnostics.blocked_intervals,1);
                lie_diagnostics_add(&w->diagnostics,&w->diagnostics.blocked_ns,now-j->diagnostic_blocked);
            }
            j->diagnostic_blocked=0;
        }
    }
    lie_worker_trace_job_locked(w,j,value?LIE_TRACE_OUTPUT_BLOCKED:LIE_TRACE_OUTPUT_RESUMED,
                       LIE_OK,j->position,0,0,true);
    pthread_mutex_unlock(&w->gate);
}
void lie_core_job_drop(lie_job *j) {
  if (atomic_fetch_sub(&j->refs, 1) != 1)
    return;
  lie_event_stream_destroy(j->events);
  lie_loop_detector_destroy(j->loop_detector);
  if (j->flow && lie_flow_destroy(&j->flow) != LIE_FLOW_OK)
    abort();
  free(j->request_storage);
  free(j->output_ids);
  free(j->scores);
  free(j->score_offsets);
  free(j->reporting_logits);
  free(j->schedule);
  free(j->prompt);
  free(j->rendered);
  free(j->text_offsets);
  lie_cache_metadata_clear(&j->restored_metadata);
  pthread_mutex_destroy(&j->gate);
  free(j);
}
void lie_core_publish_outcome(lie_job *j, lie_job_finish finish, const char *message) {
    pthread_mutex_lock(&j->gate);
    j->info.finish=finish;
    if (message) snprintf(j->info.error,sizeof(j->info.error),"%s",message);
    pthread_mutex_unlock(&j->gate);
}
void lie_core_finish_job(lie_core *w, size_t index, lie_job_finish finish,
                       const char *message) {
  lie_job *j = w->jobs[index];
  lie_error error = {0};
  lie_error plan_error = {0};
  if (j->ssd_ticket)
    lie_store_cancel(w->store, j->ssd_ticket);
  lie_core_set_output_blocked(w, j, false);
  /* Detach under the cancellation gate. An external latch call cannot race
   * sequence destruction; no backend work runs while holding this gate. */
  pthread_mutex_lock(&j->gate);
  if(w->steering_path)j->info.finish=finish; /* Refuse controls once retirement begins. */
  if(j->steering.pending){
    j->steering.pending=false;j->steering.completed=j->steering.submitted;
    j->steering.status=finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:LIE_CANCELLED;
    snprintf(j->steering.error,sizeof(j->steering.error),"job retired before steering change applied");
  }
  if(j->schedule){
    j->schedule->terminal=true;
    for(size_t i=j->schedule->completed;i<j->schedule->count;++i)
      j->schedule->results[i].status=finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:LIE_CANCELLED;
  }
  lie_sequence *sequence = j->sequence;
  j->sequence = NULL;
  pthread_mutex_unlock(&j->gate);
  int32_t terminal_token=-1;
  if (sequence) {
    if(finish==LIE_FINISH_STOP&&!j->stop.matched) {
      int32_t observed=-1;
      if(lie_sequence_terminal_token(sequence,&observed,NULL)==LIE_OK&&observed>=0)
        terminal_token=observed;
    }
    if (finish == LIE_FINISH_CANCEL)
      lie_sequence_cancel(sequence);
    lie_status closed = lie_sequence_close(&sequence, &error);
    if (closed != LIE_OK) {
      if (!error.message[0])
        snprintf(error.message, sizeof(error.message),
                 "sequence_close_failed");
      lie_worker_poison(w, &error);
      finish = LIE_FINISH_BACKEND;
      message = error.message;
    }
    if (closed == LIE_OK &&
        publish_kernel_dispatch(w,&plan_error)!=LIE_OK) {
      if (finish != LIE_FINISH_BACKEND) {
        lie_worker_poison(w,&plan_error);
        finish=LIE_FINISH_BACKEND;
        message=plan_error.message;
      }
    }
    pthread_mutex_lock(&w->gate);
    --w->info.active;
    pthread_mutex_unlock(&w->gate);
  } else {
    pthread_mutex_lock(&w->gate);
    --w->info.queued;
    pthread_mutex_unlock(&w->gate);
  }
  /* Keep immutable physical input/output witnesses until the last consumer
   * reference; protocol/parser storage never belonged to this job. */
  /* Input policy remains immutable until the last consumer releases the job:
   * semantic events can be validated after the device owner retires. */
  free(j->rendered);
  j->rendered = NULL;
  j->rendered_bytes = j->rendered_capacity = 0;
  free(j->text_offsets);
  j->text_offsets = NULL;
  free(j->reporting_logits);
  j->reporting_logits = NULL;
  pthread_mutex_lock(&j->gate);
  j->info.finish = finish;
  j->info.retired = true;
  j->completion=(lie_job_completion_info){
    .abi_version=LIE_COMPLETION_ABI,.struct_bytes=sizeof(j->completion),
    .job_id=j->trace_id,.finish=finish,.output_tokens=j->info.output_tokens,
    .reasoning_tokens=j->info.reasoning_tokens,
    .pending_close_bytes=(uint32_t)j->reasoning.pending_bytes,
    .retired=true,.thinking=j->thinking_started,
    .reasoning_open=j->reasoning.active,
    .close_seen=j->thinking_started&&!j->reasoning.active,
    .has_answer=j->has_answer,.stop_string=j->stop.matched,.terminal_token=terminal_token};
  if (message)
    snprintf(j->info.error, sizeof(j->info.error), "%s", message);
  pthread_mutex_unlock(&j->gate);
  if (finish == LIE_FINISH_CANCEL)
    (void)lie_flow_cancel(j->flow);
  else if (finish == LIE_FINISH_INVALID || finish == LIE_FINISH_BACKEND)
    (void)lie_flow_fail(j->flow, (int)finish);
  else
    (void)lie_flow_finish(j->flow);
  /* Cancellation can expose a raw terminal during prefill. Semantic clients
   * wait for retired metadata and must be woken after numerical retirement. */
  lie_worker_signal_fd(lie_flow_fd(j->flow, LIE_FLOW_OUTPUT_READY));
  pthread_mutex_lock(&w->gate);
  lie_worker_trace_job_locked(w,j,LIE_TRACE_RETIRED,
      finish==LIE_FINISH_CANCEL?LIE_CANCELLED:
      finish==LIE_FINISH_BACKEND?LIE_BACKEND_FAILED:
      finish==LIE_FINISH_INVALID?LIE_INVALID:LIE_OK,j->position,0,0,true);
  w->jobs[index] = NULL;
  ++w->completions.retired_jobs;
  w->completions.last=j->completion;
  if(finish==LIE_FINISH_STOP&&!j->stop.matched){
    if(terminal_token>=0)++w->completions.stop_token_known;
    else ++w->completions.stop_token_unknown;
    if(!j->has_answer){
      if(j->reasoning.active)++w->completions.empty_open;
      else if(j->thinking_started)++w->completions.empty_closed;
      else ++w->completions.empty_no_reasoning;
    }
  }
  if (finish == LIE_FINISH_STOP || finish == LIE_FINISH_LENGTH)
    ++w->info.completed_requests;
  else if (finish == LIE_FINISH_CANCEL)
    ++w->info.cancelled_requests;
  else
    ++w->info.failed_requests;
  if (finish == LIE_FINISH_STOP && j->info.reasoning_tokens && !j->has_answer)
    ++w->info.reasoning_only_stops;
  if (finish == LIE_FINISH_LENGTH) {
    if (j->reasoning.active) ++w->info.length_in_reasoning;
    else ++w->info.length_in_answer;
  }
  pthread_mutex_unlock(&w->gate);
  lie_worker_signal_fd(w->notice);
  lie_core_job_drop(j); /* No access to j after retiring the worker reference. */
}
void lie_job_release(lie_job *j) { lie_job_cancel(j); lie_core_job_drop(j); }

void lie_job_retain(lie_job *j) {
  if (j)
    atomic_fetch_add(&j->refs, 1);
}

void lie_job_cancel(lie_job *j) {
    lie_flow_state state; (void)lie_flow_snapshot(j->flow,&state);
    if (state.terminal_observed && (!atomic_load(&j->semantic_active)||atomic_load(&j->semantic_done))) return;
    bool first=!atomic_exchange(&j->cancel,true);
    pthread_mutex_lock(&j->gate);
    if (j->sequence) lie_sequence_cancel(j->sequence); /* ABI latch only, no wait. */
    pthread_mutex_unlock(&j->gate);
    /* Never nest metadata gates or wait for provider completion. This records
     * first cancellation observed within the owner dispatch interval, not HIP
     * submission, kernel preemption or every possible cancellation race. */
    lie_core *w=j->owner;
    if (first) {
        pthread_mutex_lock(&w->gate);
        if (j->executing) {
            if (w->info.executor_phase==LIE_EXECUTOR_PREFILL) ++w->info.cancel_during_prefill;
            else if (w->info.executor_phase==LIE_EXECUTOR_DECODE) ++w->info.cancel_during_decode;
        }
        pthread_mutex_unlock(&w->gate);
    }
    (void)lie_flow_cancel(j->flow); lie_worker_signal_fd(w->wake);
}
