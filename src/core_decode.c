/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/inference.h"
#include "diagnostics.h"
#include "throughput.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
/* Resolve the output budget before batch admission. The owner alone changes
 * forcing_reasoning; the inference layer receives only the bounded row. */
static uint32_t decode_step_budget(lie_job *j,
                                   const lie_core_owner_view *wi) {
  uint32_t steps =
      wi->speculative_supported && !j->request.stop_count &&
              !j->request.generation.logprobs &&
              !j->request.generation.logit_bias_count
          ? (j->output_limit - j->info.output_tokens < wi->mtp_max_output_tokens
                 ? j->output_limit - j->info.output_tokens
                 : wi->mtp_max_output_tokens)
          : 1;
  uint64_t boundary = lie_core_steering_boundary(j);
  if (boundary - j->position < steps)
    steps = (uint32_t)(boundary - j->position);
  if (j->reasoning_close_count && j->reasoning.active) {
    unsigned close_at = j->request.chat.reasoning.budget_tokens -
                        (unsigned)j->reasoning_close_count;
    if (j->info.reasoning_tokens >= close_at) {
      j->forcing_reasoning = true;
      steps = 1;
    } else if (steps > close_at - j->info.reasoning_tokens) {
      steps = close_at - j->info.reasoning_tokens;
    }
  }
  return steps;
}

/* Preserve slot traversal order: it is also the row order for admission,
 * output-credit reservation and completion publication. */
static size_t collect_decode_rows(lie_core *w, const lie_core_owner_view *wi,
                                  lie_inference_row *rows, size_t *indices) {
  size_t n = 0;
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    pthread_mutex_lock(&w->gate);
    lie_job *j = w->jobs[i];
    pthread_mutex_unlock(&w->gate);
    if (j && j->sequence && j->fed == j->tokens && !j->capture_pending &&
        !j->finish_pending && lie_core_steering_boundary(j) > j->position &&
        !atomic_load(&j->cancel) && !atomic_load(&w->stop)) {
      indices[n] = i;
      rows[n] = (lie_inference_row){
          .sequence = j->sequence,
          .flow = j->flow,
          .position = j->position,
          .context = w->options.context,
          .vocab = wi->vocab_tokens,
          .step_tokens = decode_step_budget(j, wi),
      };
      ++n;
    }
  }
  return n;
}

/* The owner keeps every selected row marked executing through the one
 * numerical call and records timing before output validation begins. */
static lie_status dispatch_decode_batch(lie_core *w, lie_inference_row *rows,
                                        const size_t *indices, size_t n,
                                        lie_inference_batch *batch,
                                        const lie_core_owner_view *wi,
                                        bool *forced_rows, lie_error *error) {
  lie_status rc = LIE_OK;
  for (size_t i = 0; i < n && rc == LIE_OK; ++i) {
    if (rows[i].selected) {
      lie_job *j = w->jobs[indices[i]];
      if (j->forcing_reasoning && j->reasoning.active) {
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
  if (rc != LIE_OK)
    return rc;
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
  uint64_t started = 0, ended = 0;
  bool a = lie_worker_clock_ns(&started);
  rc = lie_inference_run(batch, error);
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
    }
  }
  trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_END,rc,
                     a&&b&&ended>=started?ended-started:0,a&&b&&ended>=started);
  w->info.executor_phase = LIE_EXECUTOR_IDLE;
  for (size_t i = 0; i < n; ++i)
    if (rows[i].selected)
      w->jobs[indices[i]]->executing = false;
  pthread_mutex_unlock(&w->gate);
  return rc;
}

/* One batch is validated before any row publishes output credit. Keep the
 * rendered bytes and their unfiltered form owned by this stack-only result. */
typedef struct {
  size_t bytes[LIE_CORE_JOBS];
  size_t original_bytes[LIE_CORE_JOBS];
  unsigned reasoning_tokens[LIE_CORE_JOBS];
  size_t answer_bytes[LIE_CORE_JOBS];
  char original[LIE_CORE_JOBS][LIE_CORE_TOKEN_BYTES];
} decode_output;

static lie_status validate_decode_batch(lie_core *w, lie_inference_row *rows,
                                        const size_t *indices, size_t n,
                                        const bool *forced_rows,
                                        decode_output *output,
                                        lie_status rc, lie_error *error) {
  for(size_t i=0;w->steering_path&&i<n&&rc==LIE_OK;++i)if(rows[i].selected&&rows[i].outcome.status==LIE_OK){
    lie_job *j=w->jobs[indices[i]];j->position=rows[i].outcome.result.position;
    rc=lie_core_steering_refresh(j,error);
  }
  /* Validate all rows before exposing any output from a shared call. */
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK &&
        rows[i].outcome.result.emitted) {
      lie_inference_row *r = &rows[i];
      for (size_t t = 0; t < r->burst.emitted && rc == LIE_OK; ++t) {
        size_t part = 0;
        rc = lie_model_token_text(w->model, r->burst.tokens[t],
                                  (char *)r->reservation.data + output->bytes[i],
                                  r->reservation.capacity - output->bytes[i], &part,
                                  error);
        if (rc == LIE_OK && (part > r->reservation.capacity - output->bytes[i] ||
                             part > LIE_CORE_TOKEN_BYTES)) {
          snprintf(error->message, sizeof(error->message),
                   "invalid_token_text_size");
          rc = LIE_BACKEND_FAILED;
        }
        if (rc == LIE_OK) {
          lie_job *j = w->jobs[indices[i]];
          bool active = j->reasoning.active;
          size_t thought = 0, answer = 0;
          if (!lie_reasoning_feed(
                  &j->reasoning, (char *)r->reservation.data + output->bytes[i], part,
                  false, NULL, NULL, part + 8, &thought, &answer))
            abort();
          if (active)
            ++output->reasoning_tokens[i];
          output->answer_bytes[i] += answer;
          output->bytes[i] += part;
        }
      }
    }
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK) {
      lie_job *j = w->jobs[indices[i]];
      lie_decode_result *d = &rows[i].outcome.result;
      if (forced_rows[i] &&
          (d->emitted != 1 || d->stop ||
           d->token != j->reasoning_close[j->reasoning_close_offset])) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error->message, sizeof(error->message), "executor_violated_forced_token");
        break;
      }
      if (j->request.eos_policy == LIE_EOS_IGNORE && d->stop) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error->message, sizeof(error->message), "executor_violated_eos_policy");
        break;
      }
      if (j->scores && d->emitted) {
        lie_token_logprobs *score = j->scores + j->info.output_tokens;
        score->reasoning = output->reasoning_tokens[i] != 0;
        score->token.token = d->token;
        score->token.logprob =
            isfinite(j->reporting_logits[d->token])
                ? j->reporting_logits[d->token] - score->token.logprob
                : -9999.0;
        rc = lie_model_token_text(w->model, d->token, score->token.text,
                                  sizeof(score->token.text),
                                  &score->token.bytes, error);
        j->score_offsets[j->info.output_tokens] = j->scored_bytes;
        j->scored_bytes += score->token.bytes;
        for (unsigned k = 0; k < score->top_count && rc == LIE_OK; ++k)
          rc = lie_model_token_text(
              w->model, score->top[k].token, score->top[k].text,
              sizeof(score->top[k].text), &score->top[k].bytes, error);
      }
      output->original_bytes[i] = output->bytes[i];
      if (j->request.stop_count && output->bytes[i])
        memcpy(output->original[i], rows[i].reservation.data, output->bytes[i]);
      bool end = d->stop ||
                 j->info.output_tokens + d->emitted >= j->output_limit;
      size_t prefix = output->bytes[i] - output->answer_bytes[i], visible = output->answer_bytes[i];
      if (rc == LIE_OK &&
          !lie_stop_feed(&j->stop, &j->request,
                         (char *)rows[i].reservation.data + prefix, &visible,
                         rows[i].reservation.capacity - prefix,
                         end && !j->reasoning.active)) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error->message, sizeof(error->message), "stop_filter_capacity");
      }
      output->bytes[i] = prefix + visible;
      output->answer_bytes[i] = visible;
      if (j->stop.matched)
        d->stop = 1;
    }
  return rc;
}

/* Publish only after the whole batch has passed validation. On failure or
 * cancellation, abort each reserved credit before retiring its job. */
static bool publish_decode_batch(lie_core *w, lie_inference_row *rows,
                                 const size_t *indices, size_t n,
                                 const bool *forced_rows,
                                 const decode_output *output, lie_status rc,
                                 lie_error *error, bool selected) {
  bool progress = selected > 0;
  for (size_t i = 0; i < n; ++i) {
    lie_inference_row *r = &rows[i];
    lie_job *j = w->jobs[indices[i]];
    if (rc != LIE_OK) {
      lie_core_publish_outcome(j, LIE_FINISH_BACKEND, error->message);
      if (r->reserved)
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
      lie_core_finish_job(w, indices[i], LIE_FINISH_BACKEND, error->message);
      progress = true;
      continue;
    }
    if (r->outcome.status == LIE_CANCELLED || atomic_load(&j->cancel)) {
      lie_core_publish_outcome(j, LIE_FINISH_CANCEL, "cancelled");
      (void)lie_flow_cancel(j->flow);
      if (r->reserved)
        (void)lie_flow_abort(j->flow, r->reservation.ticket, LIE_FINISH_CANCEL);
      lie_core_finish_job(w, indices[i], LIE_FINISH_CANCEL, "cancelled");
      progress = true;
      continue;
    }
    if (!r->selected)
      continue;
    lie_decode_result d = r->outcome.result;
    j->position = d.position;
    pthread_mutex_lock(&j->gate);
    j->visible_bytes += output->bytes[i];
    for (size_t t = 0; t < d.emitted; ++t)
      j->output_ids[j->info.output_tokens + t] = r->burst.tokens[t];
    j->info.mtp_drafted += r->burst.drafted;
    j->info.mtp_accepted += r->burst.accepted;
    j->info.output_tokens += d.emitted;
    j->info.reasoning_tokens += output->reasoning_tokens[i];
    uint64_t loop_before=j->loop_report.episodes,loop_reasoning=0;
    if(j->loop_detector){
      for(size_t t=0;t<r->burst.emitted;++t)
        if(lie_loop_detector_feed(j->loop_detector,r->burst.tokens[t],t<output->reasoning_tokens[i]))
          loop_reasoning+=t<output->reasoning_tokens[i];
      (void)lie_loop_detector_snapshot(j->loop_detector,&j->loop_report);
    }
    uint64_t loop_events=j->loop_report.episodes-loop_before;
    bool forced = forced_rows[i];
    if (forced) {
      ++j->reasoning_close_offset;
      ++j->info.forced_reasoning_tokens;
    }
    j->has_answer |= output->answer_bytes[i] != 0;
    bool end = d.stop || j->info.output_tokens >= j->output_limit;
    bool loop_cancel=loop_events&&j->loop_options.mode==LIE_LOOP_STOP&&!end;
    if(loop_cancel)j->loop_report.stopped=true;
    lie_loop_report loop_report=j->loop_report;
    if (end)
      j->info.finish = d.stop ? LIE_FINISH_STOP : LIE_FINISH_LENGTH;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    w->info.generated_tokens += d.emitted;
    w->info.generated_reasoning_tokens += output->reasoning_tokens[i];
    w->info.forced_reasoning_tokens += forced;
    w->info.mtp_drafted += r->burst.drafted;
    w->info.mtp_accepted += r->burst.accepted;
    if(j->loop_detector)w->loops.observed_tokens+=d.emitted;
    if(loop_events){
      w->loops.detected_jobs+=loop_before==0;
      w->loops.episodes+=loop_events;w->loops.reasoning_episodes+=loop_reasoning;
      w->loops.answer_episodes+=loop_events-loop_reasoning;
      w->loops.last_job_id=j->trace_id;w->loops.last_mode=j->loop_options.mode;
    }
    if(loop_cancel)++w->loops.stopped_jobs;
    if(loop_report.episodes&&w->loops.last_job_id==j->trace_id)w->loops.last=loop_report;
    pthread_mutex_unlock(&w->gate);
    if (j->text_complete && j->text_offsets && d.emitted) {
      if (!lie_core_cache_append_text(j,
                       j->request.stop_count
                           ? output->original[i]
                           : (const char *)r->reservation.data,
                       output->original_bytes[i])) {
        j->text_lookup = false;
        j->text_complete = false;
      } else
        j->text_offsets[j->position] = j->rendered_bytes;
    }
    if (!loop_cancel && w->options.cache_policy.enabled &&
        (w->options.prefix_cache_bytes || w->store) &&
        j->position >= w->options.cache_policy.min_tokens &&
        j->position != j->last_capture &&
        ((j->next_continued && j->position >= j->next_continued) ||
         (end && w->options.cache_policy.capture_finish))) {
      lie_store_info store;
      lie_store_snapshot(w->store, &store);
      lie_status saved = LIE_OK;
      if (store.pending) {
        j->capture_pending = end ? LIE_CACHE_EVICT : LIE_CACHE_CONTINUED;
        j->finish_pending = end;
      } else
        saved = lie_core_cache_step(w, j, false,
                           end ? LIE_CACHE_EVICT : LIE_CACHE_CONTINUED, error);
      uint32_t interval = lie_cache_continued_step(&w->options.cache_policy);
      j->next_continued =
          interval ? ((j->position / interval) + 1) * (size_t)interval : 0;
      if (saved != LIE_OK && saved != LIE_CANCELLED) {
        lie_worker_poison(w, error);
        lie_core_publish_outcome(j, LIE_FINISH_BACKEND, error->message);
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
        lie_core_finish_job(w, indices[i], LIE_FINISH_BACKEND, error->message);
        continue;
      }
    }
    /* Publish the bytes now, but let retirement set the terminal after the
     * sequence closes and any pending cache capture finishes. */
    lie_flow_status f = d.emitted
                            ? lie_flow_commit(j->flow, r->reservation.ticket,
                                              output->bytes[i], d.emitted, false)
                            : lie_flow_commit_empty(j->flow,
                                                    r->reservation.ticket);
    if (f != LIE_FLOW_OK && f != LIE_FLOW_CLOSED)
      abort();
    if(loop_cancel){
      atomic_store(&j->cancel,true);
      lie_core_finish_job(w,indices[i],LIE_FINISH_CANCEL,"generation_loop_detected");
    } else if (f == LIE_FLOW_CLOSED || atomic_load(&j->cancel))
      lie_core_finish_job(w, indices[i], LIE_FINISH_CANCEL, "cancelled");
    else if (end && !j->finish_pending)
      lie_core_finish_job(w, indices[i], d.stop ? LIE_FINISH_STOP : LIE_FINISH_LENGTH,
                 NULL);
  }
  return progress;
}

bool lie_core_decode_ready(lie_core *w) {
  lie_inference_row rows[LIE_CORE_JOBS] = {0};
  bool forced_rows[LIE_CORE_JOBS] = {0};
  size_t indices[LIE_CORE_JOBS];
  lie_core_owner_view wi = lie_core_owner_snapshot(w);
  if (wi.state != LIE_READY)
    return false;
  size_t n = collect_decode_rows(w, &wi, rows, indices);
  if (!n)
    return false;
  lie_inference_batch batch = {0};
  lie_error error = {0};
  lie_status rc = lie_inference_prepare(rows, n, wi.native_batch_capacity,
                                        &batch, &error);
  for (size_t i = 0; i < n; ++i) {
    lie_job *j = w->jobs[indices[i]];
    if (j->output_blocked != rows[i].blocked)
      lie_core_set_output_blocked(w, j, rows[i].blocked);
  }
  if (rc == LIE_OK && batch.selected)
    rc = dispatch_decode_batch(w, rows, indices, n, &batch, &wi,
                               forced_rows, &error);
  decode_output output = {0};
  rc = validate_decode_batch(w, rows, indices, n, forced_rows, &output,
                             rc, &error);
  if (rc != LIE_OK) {
    if (!error.message[0])
      snprintf(error.message, sizeof(error.message),
               "executor_dispatch_failed");
    lie_worker_poison(w, &error);
  }
  return publish_decode_batch(w, rows, indices, n, forced_rows, &output,
                              rc, &error, batch.selected > 0);
}
