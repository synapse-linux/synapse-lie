/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* FINISHED retires the slot; callers must not access the borrowed job again. */
lie_prepare_result lie_core_prepare_job(lie_core *w, size_t index,
                                      const lie_core_owner_view *wi) {
  lie_job *j = w->jobs[index];
  lie_error error = {0};
  if (wi->active >= w->options.max_active)
    return LIE_PREP_WAIT;
  lie_core_prompt_preparation prepared = {0};
  lie_prepare_result result = lie_core_prepare_prompt(w, index, wi, &prepared);
  if (result != LIE_PREP_READY)
    return result;
  lie_vision_prompt *vision = prepared.vision;
  lie_sequence *sequence = NULL;
  lie_status rc = lie_core_prepare_scope(j, vision, &error);
  if (rc == LIE_OK && lie_core_resident_text(w,j)) {
    j->text_complete = lie_core_cache_render_prompt(w, j);
    j->text_lookup = j->text_complete;
  }
  if (rc == LIE_OK)
    rc = lie_core_resident_acquire(w, j, &sequence, &error);
  if (rc != LIE_OK) {
    lie_error sequence_error = {0};
    lie_status retired = lie_core_sequence_retire(w, &sequence, j, NULL, NULL, &sequence_error);
    if (retired != LIE_OK)
      lie_core_append_lifecycle_error(&error, &sequence_error, "close",
                                      "sequence_close_failed");
    lie_status closed = lie_core_close_vision_prompt(&vision, &error);
    if (rc == LIE_BACKEND_FAILED || closed != LIE_OK || retired != LIE_OK)
      lie_worker_poison(w, &error);
    lie_core_finish_job(w, index, LIE_FINISH_BACKEND, error.message);
    return LIE_PREP_FINISHED;
  }
  rc = lie_core_configure_sequence(w, j, sequence, &vision, prepared.tools,
                          prepared.tool_count, wi,
                          &error);
  if (rc != LIE_OK) {
    lie_error close_error = {0};
    lie_status closed = lie_core_sequence_retire(w, &sequence, j, NULL, NULL, &close_error);
    if (closed != LIE_OK)
      lie_core_append_lifecycle_error(&error, &close_error, "close",
                                      "sequence_close_failed");
    if (closed != LIE_OK || rc == LIE_BACKEND_FAILED)
      lie_worker_poison(w, &error);
    lie_core_finish_job(w, index,
               rc == LIE_BACKEND_FAILED || closed != LIE_OK
                   ? LIE_FINISH_BACKEND
                   : LIE_FINISH_INVALID,
               error.message);
    return LIE_PREP_FINISHED;
  }
  pthread_mutex_lock(&w->gate);
  --w->info.queued;
  ++w->info.active;
  pthread_mutex_unlock(&w->gate);
  pthread_mutex_lock(&j->gate);
  j->sequence = sequence;
  if (atomic_load(&j->cancel))
    lie_sequence_cancel(sequence);
  j->info.prompt_tokens = (unsigned)j->tokens;
  j->info.output_token_limit = j->output_limit;
  j->info.prepared = true;
  lie_core_cache_checkpoint_targets(w, j);
  pthread_mutex_unlock(&j->gate);
  rc=lie_core_steering_schedule_apply(j,&error);
  if(rc==LIE_OK)rc=lie_core_steering_refresh(j,&error);
  if(rc!=LIE_OK){if(rc==LIE_BACKEND_FAILED)lie_worker_poison(w,&error);lie_core_finish_job(w,index,rc==LIE_BACKEND_FAILED?LIE_FINISH_BACKEND:rc==LIE_CANCELLED?LIE_FINISH_CANCEL:LIE_FINISH_INVALID,error.message);return LIE_PREP_FINISHED;}
  bool resident_text = lie_core_resident_text(w,j);
  bool snapshot_text = !j->explicit_checkpoint && (w->options.prefix_cache_bytes || w->store) &&
                       w->options.cache_policy.enabled &&
                       w->options.cache_policy.text_prefix &&
                       j->request.kind != LIE_INPUT_TOKENS;
  if (!j->text_complete && !j->explicit_checkpoint && (resident_text || w->store || snapshot_text)) {
    j->text_complete = lie_core_cache_render_prompt(w, j);
    j->text_lookup = !j->schedule && !j->request.image_count &&
                     j->request.kind != LIE_INPUT_TOKENS &&
                     (resident_text || (w->options.cache_policy.enabled &&
                                       w->options.cache_policy.text_prefix)) &&
                     (j->text_complete || j->request.cache.text_bytes);
  }
  lie_worker_signal_fd(w->notice);
  return LIE_PREP_READY;
}
