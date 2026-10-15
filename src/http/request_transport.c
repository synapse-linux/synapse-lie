/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "request_transport.h"
#include "openai_wire.h"
#include "openai_admission.h"
#include "openai_choices.h"
#include "openai_route_api.h"
#include "openai_single.h"
#include "response.h"
#include "debug_witness.h"
#include "lie/responses.h"
#include "stored_lifecycle.h"
#include "output_policy.h"
#include "telemetry.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline lie_http_pump_view lie_http_pump_borrow(connection *c) {
  return (lie_http_pump_view){
      .request = &c->request,
      .model_id = c->owner->model_id,
      .closing = &c->closing,
      .writing = &c->writing,
      .responded = &c->responded,
  };
}

void lie_http_openai_submit(connection *c, bool responses) {
  c->request.responses = responses;
  lie_http_submit_chat(c);
}
static void lie_http_job_error(connection *c, const lie_job_info *info) {
  bool invalid = info->finish == LIE_FINISH_INVALID;
  lie_http_error_detail(c, invalid ? 400 : 503,
                        invalid ? "invalid_request" : "inference_failed",
                        info->error[0] ? info->error : "inference_failed");
}
bool lie_http_terminal_failure(connection *c, const lie_job_info *info) {
  if (!lie_http_request_terminal_failure(&c->request, info))
    return false;
  if (info->output_invalid)
    lie_http_telemetry_tool_error(c->owner);
  if (!c->request.streaming || !c->responded) {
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
  if (!c || !lie_http_request_begin_replay(&c->request, c->owner->records,
                                            id, stored, after))
    return false;
  lie_http_pump_replay(c);
  return true;
}
lie_http_cancel_status lie_http_cancel_stored(connection *c, const char *id,
                                              lie_record *record) {
  if (!c)
    return LIE_HTTP_CANCEL_MISSING;
  lie_http_cancel_status status = lie_http_request_cancel_stored(
      &c->request, c->owner->records, id, record);
  if (status == LIE_HTTP_CANCEL_STARTED)
    lie_http_pump_job(c);
  return status;
}
static void output_event(uv_poll_t *poll, int status, int events) {
    connection *c=poll->data;
    if (status<0 || !(events&UV_READABLE)) { lie_http_close_connection(c); return; }
    (void)lie_job_event_drain(c->request.job);
    lie_http_pump_job(c);
}
/* The transport only schedules writes; replay content comes from the retained
 * journal projector and never consumes the original job's output credit. */
void lie_http_pump_replay(connection *c) {
  if (c->closing || c->writing || !c->request.record)
    return;
  const lie_core_request *input = lie_record_input(c->request.record);
  for (;;) {
    lie_http_replay_result next = lie_http_replay_next(
        &c->request.replay_state, c->request.record, c->owner->model_id);
    if (next.status == LIE_HTTP_REPLAY_WAIT)
      return;
    if (next.status == LIE_HTTP_REPLAY_ERROR) {
      lie_http_close_connection(c);
      return;
    }
    char *part = next.owned;
    bool terminal = next.terminal;
    lie_live_wire_view wire = lie_http_borrow_wire_view(c);
    wire.job = lie_record_job(c->request.record);
    wire.logprobs = input->generation.logprobs;
    part = lie_http_decorate_wire_view(&wire, part, true);
    part = lie_response_since(part, c->request.replay_after);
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
  if (c->request.replay) {
    lie_http_pump_replay(c);
    return;
  }
  if (c->request.choices) {
    lie_http_pump_choices(c, lie_http_pump_borrow(c));
    return;
  }
  if (c->request.await_cancel && !c->closing && !c->writing) {
    lie_record_view v;
    lie_record_snapshot(c->request.record, &v);
    if (v.done) {
      stored_request *r = lie_http_stored_find(c->owner, v.id, true);
      char *body = r ? lie_http_json_text(lie_http_stored_object(r)) : NULL;
      lie_http_respond(c, body ? 200 : 404, "application/json", body);
      free(body);
    }
    return;
  }
  lie_http_pump_single(c, lie_http_pump_borrow(c));
}
void lie_http_choice_event(uv_poll_t *poll, int status, int events) {
  choice_poll *row = poll->data;
  if (status < 0 || !(events & UV_READABLE)) {
    lie_http_close_connection(row->parent);
    return;
  }
  connection *c = row->parent;
  unsigned index = (unsigned)(row - c->choice_poll);
  lie_job_event_drain(lie_choices_job(c->request.choices, index));
  lie_http_pump_choices(c, lie_http_pump_borrow(c));
}
void lie_http_submit_chat(connection *c) {
  if (!lie_http_admit_chat(c))
    return;
  lie_http_debug_request_begin(c);
  server *s = c->owner;
  stored_request *stored = c->request.stored;
  if (c->request.choices) {
    for (unsigned i = 0; i < c->request.choice_count; ++i) {
      lie_http_choice_state *state = &c->request.choice[i];
      choice_poll *row = &c->choice_poll[i];
      row->parent = c;
      if (!lie_http_output_state_init(&state->output) ||
          uv_poll_init(&s->loop, &row->poll,
                       lie_job_event_fd(lie_choices_job(c->request.choices, i)))) {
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
    lie_http_pump_choices(c, lie_http_pump_borrow(c));
    return;
  }
  if (stored && c->request.stored_background && !c->request.streaming) {
    if (!lie_http_stored_begin_background(stored)) {
      lie_http_error_response(c, 500, "background_unavailable");
      return;
    }
    c->request.job = NULL;
    char *body = lie_http_json_text(lie_http_stored_object(stored));
    lie_http_respond(c, 200, "application/json", body);
    free(body);
    return;
  }
  if (uv_poll_init(&s->loop, &c->output_poll, lie_job_event_fd(c->request.job))) {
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
