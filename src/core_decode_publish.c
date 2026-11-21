/* SPDX-License-Identifier: MIT */
#include "core_decode_internal.h"
#include <stdio.h>
#include <stdlib.h>

/* Publish only after the whole batch has passed validation. On failure or
 * cancellation, abort each reserved credit before retiring its job. */
bool lie_core_publish_decode_batch(lie_core *w, lie_inference_row *rows,
                                 const size_t *indices, size_t n,
                                 const bool *forced_rows,
                                 const lie_core_decode_output *output,
                                 lie_status rc,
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
      if (j->reasoning_close_offset == j->reasoning_close_count &&
          !j->reasoning.active)
        j->forcing_reasoning = false;
    }
    j->has_answer |= output->answer_bytes[i] != 0;
    /* Count only released answer bytes, after reasoning and stop filtering.
     * Use locale-neutral ASCII whitespace; UTF-8 content is not discarded. */
    if(output->answer_bytes[i]&&!j->answer_non_whitespace){
      const unsigned char *answer = (const unsigned char *)r->reservation.data +
                                    output->bytes[i] - output->answer_bytes[i];
      for(size_t k=0;k<output->answer_bytes[i]&&!j->answer_non_whitespace;++k)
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
      w->loops.last_job_retired=false;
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
         (end && w->options.cache_policy.capture_finish)) && !j->explicit_checkpoint) {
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
    lie_flow_status f = (d.emitted || output->bytes[i])
                            ? lie_flow_commit(j->flow, r->reservation.ticket,
                                              output->bytes[i], d.emitted, false)
                            : lie_flow_return_empty(j->flow,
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
