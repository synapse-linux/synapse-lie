/* SPDX-License-Identifier: MIT */
#include "stored_admission.h"
#include "stored_lifecycle.h"
#include "stored_job_attach.h"
#include "stored_record_prepare.h"
#include "stored_request_internal.h"
#include "lie/metrics.h"
#include <stdlib.h>

void lie_http_stored_abort(const lie_http_stored_admission_view *view) {
  lie_http_request_state *state = view->request;
  if (!state->stored)
    return;
  lie_records_delete(view->records, state->request_id);
  lie_http_stored_dispose(state->stored);
  state->stored = NULL;
  state->stored_options = NULL;
  state->stored_store = false;
  state->stored_background = false;
  if (state->record)
    lie_record_release(state->record);
  state->record = NULL;
}

bool lie_http_stored_prepare(const lie_http_stored_admission_view *view,
                             lie_chat_request *request,
                             lie_core_request *input,
                             const lie_generation_policy *policy) {
  lie_http_request_state *state = view->request;
  stored_request *stored = calloc(1, sizeof(*stored));
  if (!stored)
    return false;
  stored->started = lie_monotonic_ns();
  lie_record *record = NULL;
  json_object *options = NULL;
  if (!lie_http_stored_record_prepare(
          view->records, view->worker, state->request_id, state->created,
          state->responses, request, input, policy, &record, &options)) {
    free(stored);
    return false;
  }
  stored->owner = view->owner;
  stored->record = record;
  stored->responses = state->responses;
  stored->store = request->store;
  stored->background = request->background;
  stored->choices = request->choices;
  stored->options = options;
  stored->foreground = view->foreground;
  stored->next = *view->stored_head;
  *view->stored_head = stored;
  state->stored = stored;
  state->stored_options = stored->options;
  state->stored_store = stored->store;
  state->stored_background = stored->background;
  state->record = lie_records_get(view->records, state->request_id, state->created);
  if (!state->record) {
    lie_http_stored_abort(view);
    return false;
  }
  return true;
}

bool lie_http_stored_attach(const lie_http_stored_admission_view *view) {
  lie_http_request_state *state = view->request;
  stored_request *stored = state->stored;
  if (!stored)
    return true;
  const lie_http_stored_job_view job_view = {
      .record = stored->record,
      .job = &state->job,
      .choices = &state->choices,
      .choice_count = state->choice_count,
      .steering_enabled = view->steering_enabled,
      .steering_choices = stored->steering_choices};
  if (!lie_http_stored_attach_job(&job_view)) {
    lie_http_stored_abort(view);
    return false;
  }
  return true;
}
