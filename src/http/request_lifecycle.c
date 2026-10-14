/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "openai_admission.h"
#include "openai_choices.h"
#include "openai_route_api.h"
#include "openai_single.h"
#include "response.h"
#include "stored_lifecycle.h"
#include "output_policy.h"
#include "telemetry.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void lie_http_openai_submit(connection *c, bool responses) {
  c->responses = responses;
  lie_http_submit_chat(c);
}
static void lie_http_job_error(connection *c, const lie_job_info *info) {
  bool invalid = info->finish == LIE_FINISH_INVALID;
  lie_http_error_detail(c, invalid ? 400 : 503,
                        invalid ? "invalid_request" : "inference_failed",
                        info->error[0] ? info->error : "inference_failed");
}
bool lie_http_terminal_failure(connection *c, const lie_job_info *info) {
  if (info->finish == LIE_FINISH_STOP || info->finish == LIE_FINISH_LENGTH)
    return false;
  if (c->choices)
    lie_choices_cancel(c->choices);
  if (info->output_invalid)
    lie_http_telemetry_tool_error(c->owner);
  if (!c->streaming || !c->responded) {
    if (info->output_invalid)
      lie_http_error_detail(c, 502, "invalid_tool_output", info->error);
    else
      lie_http_job_error(c, info);
  }
  return true;
}
uint32_t lie_http_output_policy_limit(server *s) {
  return lie_http_worker_output_policy_limit(s->worker);
}
bool lie_http_backend_ready(server *s) {
    if (!s->worker || s->stopping) return false;
    lie_worker_info info; lie_worker_snapshot(s->worker,&info);
    return info.state==LIE_READY;
}
bool lie_http_begin_stored_replay(connection *c, const char *id,
                                  const lie_http_stored_route_view *stored,
                                  int64_t after) {
  if (!c || !id || !stored || strlen(id) >= sizeof(c->request_id))
    return false;
  lie_record *record = lie_records_get(c->owner->records, id,
                                        (int64_t)time(NULL));
  if (!record)
    return false;
  c->record = record;
  c->replay = true;
  c->replay_state.event = &c->delivery.event;
  c->responses = true;
  c->streaming = true;
  c->replay_after = after;
  lie_record_view view;
  lie_record_snapshot(record, &view);
  memcpy(c->request_id, id, strlen(id) + 1);
  c->created = view.created;
  const lie_core_request *input = lie_record_input(record);
  c->buffer_tool_turn = input->chat.tool_count ||
                        input->tool_choice != LIE_TOOLS_AUTO ||
                        (input->stop_count && input->generation.logprobs);
  c->wire_options = json_object_get(stored->options);
  json_object_object_add(c->wire_options, "store",
                         json_object_new_boolean(stored->store));
  json_object_object_add(c->wire_options, "background",
                         json_object_new_boolean(stored->background));
  lie_http_pump_replay(c);
  return true;
}
lie_http_cancel_status lie_http_cancel_stored(connection *c, const char *id,
                                              lie_record *record) {
  if (!c || !id || !record)
    return LIE_HTTP_CANCEL_MISSING;
  lie_record *observer = lie_records_get(c->owner->records, id,
                                          (int64_t)time(NULL));
  if (!observer)
    return LIE_HTTP_CANCEL_MISSING;
  if (!lie_record_cancel(record)) {
    lie_record_release(observer);
    return LIE_HTTP_CANCEL_REFUSED;
  }
  c->record = observer;
  c->await_cancel = true;
  lie_record_pump(record);
  lie_http_pump_job(c);
  return LIE_HTTP_CANCEL_STARTED;
}
static void output_event(uv_poll_t *poll, int status, int events) {
    connection *c=poll->data;
    if (status<0 || !(events&UV_READABLE)) { lie_http_close_connection(c); return; }
    (void)lie_job_event_drain(c->job);
    lie_http_pump_job(c);
}
/* The transport only schedules writes; replay content comes from the retained
 * journal projector and never consumes the original job's output credit. */
void lie_http_pump_replay(connection *c) {
  if (c->closing || c->writing || !c->record)
    return;
  const lie_core_request *input = lie_record_input(c->record);
  for (;;) {
    lie_http_replay_result next = lie_http_replay_next(
        &c->replay_state, c->record, c->owner->model_id);
    if (next.status == LIE_HTTP_REPLAY_WAIT)
      return;
    if (next.status == LIE_HTTP_REPLAY_ERROR) {
      lie_http_close_connection(c);
      return;
    }
    char *part = next.owned;
    bool terminal = next.terminal;
    c->job = lie_record_job(c->record);
    c->logprobs = input->generation.logprobs;
    part = lie_http_decorate_wire(c, part, true);
    c->job = NULL;
    c->logprobs = false;
    part = lie_response_since(part, c->replay_after);
    if (!part) {
      lie_http_close_connection(c);
      return;
    }
    if (!c->responded) {
      lie_http_begin_stream(c, part,
                            terminal ? WRITE_STREAM_END : WRITE_STREAM, false);
      return;
    }
    if (!*part) {
      free(part);
      if (terminal) {
        lie_http_close_connection(c);
        return;
      }
      continue;
    }
    lie_http_queue_write(c, part, strlen(part),
                terminal ? WRITE_STREAM_END : WRITE_STREAM);
    return;
  }
}
void lie_http_pump_job(connection *c) {
  if (c->replay) {
    lie_http_pump_replay(c);
    return;
  }
  if (c->choices) {
    lie_http_pump_choices(c);
    return;
  }
  if (c->await_cancel && !c->closing && !c->writing) {
    lie_record_view v;
    lie_record_snapshot(c->record, &v);
    if (v.done) {
      stored_request *r = lie_http_stored_find(c->owner, v.id, true);
      char *body = r ? lie_http_json_text(lie_http_stored_object(r)) : NULL;
      lie_http_respond(c, body ? 200 : 404, "application/json", body);
      free(body);
    }
    return;
  }
  lie_http_pump_single(c);
}
void lie_http_submit_chat(connection *c) {
  if (!lie_http_admit_chat(c))
    return;
  server *s = c->owner;
  stored_request *stored = c->stored;
  if (c->choices) {
    lie_http_output_state_dispose(&c->output);
    for (unsigned i = 0; i < c->choice_count; ++i) {
      choice_output *row = &c->choice[i];
      row->parent = c;
      if (!lie_http_output_state_init(&row->output) ||
          uv_poll_init(&s->loop, &row->poll,
                       lie_job_event_fd(lie_choices_job(c->choices, i)))) {
        lie_http_close_connection(c);
        return;
      }
      row->initialized = true;
      row->poll.data = row;
      ++c->handles;
      if (uv_poll_start(&row->poll, UV_READABLE, lie_http_choice_event)) {
        lie_http_close_connection(c);
        return;
      }
    }
    lie_http_pump_choices(c);
    return;
  }
  if (stored && c->stored_background && !c->streaming) {
    if (!lie_http_stored_begin_background(stored)) {
      lie_http_error_response(c, 500, "background_unavailable");
      return;
    }
    c->job = NULL;
    char *body = lie_http_json_text(lie_http_stored_object(stored));
    lie_http_respond(c, 200, "application/json", body);
    free(body);
    return;
  }
  if (uv_poll_init(&s->loop, &c->output_poll, lie_job_event_fd(c->job))) {
    lie_http_close_connection(c);
    return;
  }
  c->output_poll.data = c;
  c->poll_initialized = true;
  ++c->handles;
  if (uv_poll_start(&c->output_poll, UV_READABLE, output_event)) {
    lie_http_close_connection(c);
    return;
  }
  lie_http_pump_job(c);
}

void lie_http_retire_request(connection *c, bool server_stopping) {
  if (c->stored)
    lie_http_stored_detach(c->stored, server_stopping);
  if (c->record)
    lie_record_release(c->record);
  if (c->choices)
    lie_choices_release(c->choices);
  else if (!c->record && c->job)
    lie_job_release(c->job);
  json_object_put(c->wire_options);
  for (unsigned i = 0; i < c->choice_count; ++i) {
    lie_http_output_state_dispose(&c->choice[i].output);
    json_object_put(c->choice[i].completion);
  }
  lie_http_output_state_dispose(&c->output);
}
