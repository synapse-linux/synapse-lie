/* SPDX-License-Identifier: MIT */
#include "stored_admission.h"
#include "openai_stored_wire.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include <stdlib.h>
#include <string.h>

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
  json_object *source = NULL, *instructions = NULL;
  if (c->responses) {
    json_object_object_get_ex(request->json_owner, "lie_response", &source);
    json_object_object_get_ex(source, "instructions", &instructions);
  }
  unsigned auto_limit = input->max_tokens;
  if (!input->max_tokens) {
    lie_core_info core_info;
    lie_core_snapshot(s->worker, &core_info);
    input->max_tokens = core_info.model.context_tokens - 1 <
                                policy->max_output_tokens
                            ? core_info.model.context_tokens - 1
                            : policy->max_output_tokens;
  }
  lie_record *record =
      stored ? lie_records_insert(s->records, c->request_id, c->created, input,
                                  instructions ? 1 : 0, request->background)
             : NULL;
  input->max_tokens = auto_limit;
  if (!record) {
    free(stored);
    return false;
  }
  stored->started = lie_monotonic_ns();
  stored->owner = s;
  stored->record = record;
  stored->responses = c->responses;
  stored->store = request->store;
  stored->background = request->background;
  stored->choices = request->choices;
  stored->options = lie_http_stored_options(request, c->responses);
  size_t options_charge =
      stored->options ? strlen(json_object_to_json_string_ext(
                            stored->options, JSON_C_TO_STRING_PLAIN)) *
                                8 +
                            8192
                      : 0;
  if (!stored->options || !lie_record_charge(record, options_charge)) {
    lie_records_delete(s->records, c->request_id);
    lie_record_release(record);
    json_object_put(stored->options);
    free(stored);
    return false;
  }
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
