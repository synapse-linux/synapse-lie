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
bool lie_core_decode_ready(lie_core *w) {
  lie_inference_row rows[LIE_CORE_JOBS] = {0};
  bool forced_rows[LIE_CORE_JOBS] = {0};
  size_t indices[LIE_CORE_JOBS], n = 0;
  lie_core_info wi;
  lie_core_snapshot(w, &wi);
  if (wi.state != LIE_READY)
    return false;
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i) {
    pthread_mutex_lock(&w->gate);
    lie_job *j = w->jobs[i];
    pthread_mutex_unlock(&w->gate);
    if (j && j->sequence && j->fed == j->tokens && !j->capture_pending &&
        !j->finish_pending && lie_worker_steering_boundary(j)>j->position && !atomic_load(&j->cancel) &&
        !atomic_load(&w->stop)) {
      indices[n] = i;
      rows[n] = (lie_inference_row){
          .sequence = j->sequence,
          .flow = j->flow,
          .position = j->position,
          .context = w->options.context,
          .vocab = wi.model.vocab_tokens,
          .step_tokens =
              wi.model.speculative_supported && !j->request.stop_count &&
                      !j->request.generation.logprobs &&
                      !j->request.generation.logit_bias_count
                  ? (j->output_limit - j->info.output_tokens <
                             wi.mtp.max_output_tokens
                         ? j->output_limit - j->info.output_tokens
                         : wi.mtp.max_output_tokens)
                  : 1};
      uint64_t boundary=lie_worker_steering_boundary(j);
      if(boundary-j->position<rows[n].step_tokens)rows[n].step_tokens=(uint32_t)(boundary-j->position);
      if (j->reasoning_close_count && j->reasoning.active &&
          !j->forcing_reasoning) {
        unsigned close_at = j->request.chat.reasoning.budget_tokens -
                            (unsigned)j->reasoning_close_count;
        if (j->info.reasoning_tokens >= close_at) {
          j->forcing_reasoning = true;
          rows[n].step_tokens = 1;
        } else if (rows[n].step_tokens > close_at - j->info.reasoning_tokens)
          rows[n].step_tokens = close_at - j->info.reasoning_tokens;
      }
      /* Continue the whole provider-declared suffix even after its close
       * marker changes the channel decoder to answer mode. */
      if (j->forcing_reasoning)
        rows[n].step_tokens = 1;
      ++n;
    }
  }
  if (!n)
    return false;
  lie_inference_batch batch = {0};
  lie_error error = {0};
  lie_status rc = lie_inference_prepare(rows, n, wi.model.native_batch_capacity,
                                        &batch, &error);
  for (size_t i = 0; i < n; ++i) {
    lie_job *j = w->jobs[indices[i]];
    if (j->output_blocked != rows[i].blocked)
      lie_core_set_output_blocked(w, j, rows[i].blocked);
  }
  if (rc == LIE_OK && batch.selected) {
    for (size_t i = 0; i < n && rc == LIE_OK; ++i) {
      if (rows[i].selected) {
        lie_job *j = w->jobs[indices[i]];
        if (j->forcing_reasoning) {
          if (j->reasoning_close_offset >= j->reasoning_close_count) {
            rc = LIE_BACKEND_FAILED;
            snprintf(error.message, sizeof(error.message), "reasoning_close_did_not_close_frame");
          } else
            rc = lie_sequence_force_next_token(j->sequence,
                j->reasoning_close[j->reasoning_close_offset], &error);
          if (rc != LIE_OK) break;
          forced_rows[i] = true;
        }
        if (j->request.generation.logprobs) {
          size_t needed = 0;
          rc = lie_sequence_sampling_logits(j->sequence, j->reporting_logits,
                                            wi.model.vocab_tokens, &needed,
                                            &error);
          if (rc == LIE_OK &&
              (needed != wi.model.vocab_tokens ||
               !lie_logprob_row(j->reporting_logits, needed,
                                j->request.generation.top_logprobs,
                                j->scores + j->info.output_tokens))) {
            rc = LIE_BACKEND_FAILED;
            snprintf(error.message, sizeof(error.message),
                     "invalid_target_reporting_logits");
          }
        }
      }
    }
    bool dispatched=rc==LIE_OK;
    pthread_mutex_lock(&w->gate);
    w->info.executor_phase = LIE_EXECUTOR_DECODE;
    ++w->info.decode_started;
    if (batch.selected > 1) {
      ++w->info.decode_batches;
      w->info.decode_batch_rows += batch.selected;
    } else
      ++w->info.decode_single_calls;
    for (size_t i = 0; i < n; ++i)
      if (rows[i].selected)
        w->jobs[indices[i]]->executing = true;
    if(dispatched){
      lie_scheduler_count(&w->scheduler,&w->scheduler.info.decode_dispatches);
      trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_BEGIN,LIE_OK,0,true);
    }
    pthread_mutex_unlock(&w->gate);
    uint64_t started = 0, ended = 0;
    bool a = lie_worker_clock_ns(&started);
    if (rc == LIE_OK)
      rc = lie_inference_run(&batch, &error);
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
    if(dispatched){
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
    if(dispatched)trace_batch_locked(w,rows,indices,n,LIE_TRACE_DECODE_END,rc,
                                      a&&b&&ended>=started?ended-started:0,a&&b&&ended>=started);
    w->info.executor_phase = LIE_EXECUTOR_IDLE;
    for (size_t i = 0; i < n; ++i)
      if (rows[i].selected)
        w->jobs[indices[i]]->executing = false;
    pthread_mutex_unlock(&w->gate);
  }
  size_t bytes[LIE_CORE_JOBS] = {0}, original_bytes[LIE_CORE_JOBS] = {0};
  unsigned reasoning_tokens[LIE_CORE_JOBS] = {0};
  size_t answer_bytes[LIE_CORE_JOBS] = {0};
  char original[LIE_CORE_JOBS][LIE_CORE_TOKEN_BYTES];
  for(size_t i=0;w->steering_path&&i<n&&rc==LIE_OK;++i)if(rows[i].selected&&rows[i].outcome.status==LIE_OK){
    lie_job *j=w->jobs[indices[i]];j->position=rows[i].outcome.result.position;
    rc=lie_worker_steering_refresh(j,&error);
  }
  /* Validate all rows before exposing any output from a shared call. */
  for (size_t i = 0; i < n && rc == LIE_OK; ++i)
    if (rows[i].selected && rows[i].outcome.status == LIE_OK &&
        rows[i].outcome.result.emitted) {
      lie_inference_row *r = &rows[i];
      for (size_t t = 0; t < r->burst.emitted && rc == LIE_OK; ++t) {
        size_t part = 0;
        rc = lie_model_token_text(w->model, r->burst.tokens[t],
                                  (char *)r->reservation.data + bytes[i],
                                  r->reservation.capacity - bytes[i], &part,
                                  &error);
        if (rc == LIE_OK && (part > r->reservation.capacity - bytes[i] ||
                             part > LIE_CORE_TOKEN_BYTES)) {
          snprintf(error.message, sizeof(error.message),
                   "invalid_token_text_size");
          rc = LIE_BACKEND_FAILED;
        }
        if (rc == LIE_OK) {
          lie_job *j = w->jobs[indices[i]];
          bool active = j->reasoning.active;
          size_t thought = 0, answer = 0;
          if (!lie_reasoning_feed(
                  &j->reasoning, (char *)r->reservation.data + bytes[i], part,
                  false, NULL, NULL, part + LIE_REASONING_MARKER_BYTES,
                  &thought, &answer))
            abort();
          if (active)
            ++reasoning_tokens[i];
          answer_bytes[i] += answer;
          bytes[i] += part;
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
        snprintf(error.message, sizeof(error.message), "executor_violated_forced_token");
        break;
      }
      if (j->request.eos_policy == LIE_EOS_IGNORE && d->stop) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message), "executor_violated_eos_policy");
        break;
      }
      if (j->scores && d->emitted) {
        lie_token_logprobs *score = j->scores + j->info.output_tokens;
        score->reasoning = reasoning_tokens[i] != 0;
        score->token.token = d->token;
        score->token.logprob =
            isfinite(j->reporting_logits[d->token])
                ? j->reporting_logits[d->token] - score->token.logprob
                : -9999.0;
        rc = lie_model_token_text(w->model, d->token, score->token.text,
                                  sizeof(score->token.text),
                                  &score->token.bytes, &error);
        j->score_offsets[j->info.output_tokens] = j->scored_bytes;
        j->scored_bytes += score->token.bytes;
        for (unsigned k = 0; k < score->top_count && rc == LIE_OK; ++k)
          rc = lie_model_token_text(
              w->model, score->top[k].token, score->top[k].text,
              sizeof(score->top[k].text), &score->top[k].bytes, &error);
      }
      original_bytes[i] = bytes[i];
      if (j->request.stop_count && bytes[i])
        memcpy(original[i], rows[i].reservation.data, bytes[i]);
      bool end = d->stop ||
                 j->info.output_tokens + d->emitted >= j->output_limit;
      size_t prefix = bytes[i] - answer_bytes[i], visible = answer_bytes[i];
      if (rc == LIE_OK &&
          !lie_stop_feed(&j->stop, &j->request,
                         (char *)rows[i].reservation.data + prefix, &visible,
                         rows[i].reservation.capacity - prefix,
                         end && !j->reasoning.active)) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message), "stop_filter_capacity");
      }
      bytes[i] = prefix + visible;
      answer_bytes[i] = visible;
      if (j->stop.matched)
        d->stop = 1;
    }
  if (rc != LIE_OK) {
    if (!error.message[0])
      snprintf(error.message, sizeof(error.message),
               "executor_dispatch_failed");
    lie_worker_poison(w, &error);
  }
  bool progress = batch.selected > 0;
  for (size_t i = 0; i < n; ++i) {
    lie_inference_row *r = &rows[i];
    lie_job *j = w->jobs[indices[i]];
    if (rc != LIE_OK) {
      lie_core_publish_outcome(j, LIE_FINISH_BACKEND, error.message);
      if (r->reserved)
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
      lie_core_finish_job(w, indices[i], LIE_FINISH_BACKEND, error.message);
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
    j->visible_bytes += bytes[i];
    for (size_t t = 0; t < d.emitted; ++t)
      j->output_ids[j->info.output_tokens + t] = r->burst.tokens[t];
    j->info.mtp_drafted += r->burst.drafted;
    j->info.mtp_accepted += r->burst.accepted;
    j->info.output_tokens += d.emitted;
    j->info.reasoning_tokens += reasoning_tokens[i];
    uint64_t loop_before=j->loop_report.episodes,loop_reasoning=0;
    if(j->loop_detector){
      for(size_t t=0;t<r->burst.emitted;++t)
        if(lie_loop_detector_feed(j->loop_detector,r->burst.tokens[t],t<reasoning_tokens[i]))
          loop_reasoning+=t<reasoning_tokens[i];
      (void)lie_loop_detector_snapshot(j->loop_detector,&j->loop_report);
    }
    uint64_t loop_events=j->loop_report.episodes-loop_before;
    bool forced = forced_rows[i];
    if (forced) {
      ++j->reasoning_close_offset;
      ++j->info.forced_reasoning_tokens;
      if (j->reasoning_close_offset == j->reasoning_close_count &&
          !j->reasoning.active)
        j->forcing_reasoning = false;
    }
    j->has_answer |= answer_bytes[i] != 0;
    /* Count only released answer bytes, after reasoning and stop filtering.
     * Use locale-neutral ASCII whitespace; UTF-8 content is not discarded. */
    if(answer_bytes[i]&&!j->answer_non_whitespace){
      const unsigned char *answer = (const unsigned char *)r->reservation.data +
                                    bytes[i] - answer_bytes[i];
      for(size_t k=0;k<answer_bytes[i]&&!j->answer_non_whitespace;++k)
        j->answer_non_whitespace=answer[k]!=' '&&answer[k]!='\t'&&answer[k]!='\r'&&
                                answer[k]!='\n'&&answer[k]!='\v'&&answer[k]!='\f';
    }
    bool end = d.stop || j->info.output_tokens >= j->output_limit;
    bool loop_cancel=loop_events&&j->loop_options.mode==LIE_LOOP_STOP&&!end;
    if(loop_cancel)j->loop_report.stopped=true;
    lie_loop_report loop_report=j->loop_report;
    if (end)
      j->info.finish = d.stop ? LIE_FINISH_STOP : LIE_FINISH_LENGTH;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    w->info.generated_tokens += d.emitted;
    w->info.generated_reasoning_tokens += reasoning_tokens[i];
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
                           ? original[i]
                           : (const char *)r->reservation.data,
                       original_bytes[i])) {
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
                           end ? LIE_CACHE_EVICT : LIE_CACHE_CONTINUED, &error);
      uint32_t interval = lie_cache_continued_step(&w->options.cache_policy);
      j->next_continued =
          interval ? ((j->position / interval) + 1) * (size_t)interval : 0;
      if (saved != LIE_OK && saved != LIE_CANCELLED) {
        lie_worker_poison(w, &error);
        lie_core_publish_outcome(j, LIE_FINISH_BACKEND, error.message);
        (void)lie_flow_abort(j->flow, r->reservation.ticket,
                             LIE_FINISH_BACKEND);
        lie_core_finish_job(w, indices[i], LIE_FINISH_BACKEND, error.message);
        continue;
      }
    }
    /* The legacy raw flow can close at EOS. Semantic TURN_END additionally
     * waits for lie_core_finish_job to retire the sequence and cache work. */
    lie_flow_status f = lie_flow_commit(j->flow, r->reservation.ticket,
                                        bytes[i], d.emitted, end);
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
