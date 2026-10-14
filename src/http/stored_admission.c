/* SPDX-License-Identifier: MIT */
#include "stored_admission.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include "stored_record_prepare.h"
#include <stdlib.h>

void lie_http_stored_abort(connection *c) {
  if (!c->stored)
    return;
  lie_records_delete(c->owner->records, c->request_id);
  lie_http_stored_dispose(c->stored);
  c->stored = NULL;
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
  if (c->choices)
    lie_job_retain(c->job);
  size_t extra_charge = 0;
  for (unsigned i = 1;
       s->steering_enabled && c->choices && i < c->choice_count; ++i) {
    size_t bytes = lie_job_retention_bytes(lie_choices_job(c->choices, i));
    if (bytes > SIZE_MAX - extra_charge) {
      extra_charge = SIZE_MAX;
      break;
    }
    extra_charge += bytes;
  }
  if (!lie_record_charge(stored->record, extra_charge) ||
      !lie_record_attach(stored->record, c->job)) {
    if (c->choices)
      lie_job_release(c->job);
    lie_job_cancel(c->job);
    if (c->choices) {
      lie_choices_cancel(c->choices);
      lie_choices_release(c->choices);
      c->choices = NULL;
    } else
      lie_job_release(c->job);
    c->job = NULL;
    lie_http_stored_abort(c);
    return false;
  }
  for (unsigned i = 1;
       s->steering_enabled && c->choices && i < c->choice_count; ++i) {
    stored->steering_choices[i] = lie_choices_job(c->choices, i);
    lie_job_retain(stored->steering_choices[i]);
  }
  return true;
}
