/* SPDX-License-Identifier: MIT */
#include "stored_admission.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include "stored_job_attach.h"
#include "stored_record_prepare.h"
#include "stored_request_internal.h"
#include <stdlib.h>

void lie_http_stored_abort(connection *c) {
  if (!c->request.stored)
    return;
  lie_records_delete(c->owner->records, c->request.request_id);
  lie_http_stored_dispose(c->request.stored);
  c->request.stored = NULL;
  c->request.stored_options = NULL;
  c->request.stored_store = false;
  c->request.stored_background = false;
  if (c->request.record)
    lie_record_release(c->request.record);
  c->request.record = NULL;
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
          s->records, s->worker, c->request.request_id, c->request.created, c->request.responses,
          request, input, policy, &record, &options)) {
    free(stored);
    return false;
  }
  stored->owner = s;
  stored->record = record;
  stored->responses = c->request.responses;
  stored->store = request->store;
  stored->background = request->background;
  stored->choices = request->choices;
  stored->options = options;
  stored->foreground = c;
  stored->next = s->stored;
  s->stored = stored;
  c->request.stored = stored;
  c->request.stored_options = stored->options;
  c->request.stored_store = stored->store;
  c->request.stored_background = stored->background;
  c->request.record = lie_records_get(s->records, c->request.request_id, c->request.created);
  if (!c->request.record) {
    lie_http_stored_abort(c);
    return false;
  }
  return true;
}

bool lie_http_stored_attach(connection *c) {
  stored_request *stored = c->request.stored;
  if (!stored)
    return true;
  server *s = c->owner;
  const lie_http_stored_job_view view = {
      .record = stored->record,
      .job = &c->request.job,
      .choices = &c->request.choices,
      .choice_count = c->request.choice_count,
      .steering_enabled = s->steering_enabled,
      .steering_choices = stored->steering_choices};
  if (!lie_http_stored_attach_job(&view)) {
    lie_http_stored_abort(c);
    return false;
  }
  return true;
}
