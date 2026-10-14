/* SPDX-License-Identifier: MIT */
#include "stored_admission.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include "stored_job_attach.h"
#include "stored_record_prepare.h"
#include "stored_request_internal.h"
#include <stdlib.h>

void lie_http_stored_abort(connection *c) {
  if (!c->stored)
    return;
  lie_records_delete(c->owner->records, c->request_id);
  lie_http_stored_dispose(c->stored);
  c->stored = NULL;
  c->stored_options = NULL;
  c->stored_store = false;
  c->stored_background = false;
  if (c->record)
    lie_record_release(c->record);
  c->record = NULL;
}

bool lie_http_stored_prepare(connection *c, lie_chat_request *request,
                             lie_core_request *input,
                             const lie_generation_policy *policy) {
  server *s = c->owner;
  stored_request *stored = calloc(1, sizeof(*stored));
  if (!stored)
    return false;
  stored->started = lie_monotonic_ns();
  lie_record *record = NULL;
  json_object *options = NULL;
  if (!lie_http_stored_record_prepare(
          s->records, s->worker, c->request_id, c->created, c->responses,
          request, input, policy, &record, &options)) {
    free(stored);
    return false;
  }
  stored->owner = s;
  stored->record = record;
  stored->responses = c->responses;
  stored->store = request->store;
  stored->background = request->background;
  stored->choices = request->choices;
  stored->options = options;
  stored->foreground = c;
  stored->next = s->stored;
  s->stored = stored;
  c->stored = stored;
  c->stored_options = stored->options;
  c->stored_store = stored->store;
  c->stored_background = stored->background;
  c->record = lie_records_get(s->records, c->request_id, c->created);
  if (!c->record) {
    lie_http_stored_abort(c);
    return false;
  }
  return true;
}

bool lie_http_stored_attach(connection *c) {
  stored_request *stored = c->stored;
  if (!stored)
    return true;
  server *s = c->owner;
  const lie_http_stored_job_view view = {
      .record = stored->record,
      .job = &c->job,
      .choices = &c->choices,
      .choice_count = c->choice_count,
      .steering_enabled = s->steering_enabled,
      .steering_choices = stored->steering_choices};
  if (!lie_http_stored_attach_job(&view)) {
    lie_http_stored_abort(c);
    return false;
  }
  return true;
}
