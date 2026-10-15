/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "actuator_api.h"
#include "openai_route_api.h"
#include "openai_wire.h"
#include "request_transport.h"
#include "openai_stored.h"
#include "openai_admission.h"
#include "stored_admission.h"
#include "stored_lifecycle.h"
#include "stored_transport.h"
#include "lie/model_config.h"

lie_actuator_view lie_http_actuator_view(connection *c) {
  return (lie_actuator_view){.owner = c->owner, .url = c->url,
                             .method = c->parser.method, .body = c->body,
                             .body_size = c->body_size,
                             .worker = c->owner->worker,
                             .metrics = c->owner->metrics,
                             .instance = c->owner->instance};
}

lie_http_admission_view lie_http_openai_admission_borrow(connection *c) {
  server *s = c->owner;
  lie_http_admission_view view = {
      .owner = s,
      .request = &c->request,
      .body = c->body,
      .body_size = c->body_size,
      .model_id = s->model_id,
      .instance = s->instance,
      .worker = s->worker,
      .request_counter = &s->request_counter,
  };
  view.headers_valid=lie_http_headers_cache(&c->headers,&view.cache_context);
  return view;
}

lie_http_stored_admission_view lie_http_stored_admission_borrow(connection *c) {
  server *s = c->owner;
  return (lie_http_stored_admission_view){
      .owner = s,
      .foreground = c,
      .stored_head = &s->stored,
      .request = &c->request,
      .records = s->records,
      .worker = s->worker,
      .steering_enabled = s->steering_enabled,
  };
}

lie_http_stored_owner_view lie_http_stored_owner_borrow(server *s) {
  return (lie_http_stored_owner_view){
      .head = &s->stored,
      .records = s->records,
      .loop = &s->loop,
      .model_id = s->model_id,
      .inference_timeout_ns = s->inference_timeout_ns,
  };
}

void lie_http_stored_notify_replays(server *s, lie_record *record) {
  for (connection *c = s->connections; c; c = c->next)
    if (c->request.replay && c->request.record == record)
      lie_http_pump_replay(c);
}

lie_openai_route_view lie_http_openai_route_view(connection *c) {
  return (lie_openai_route_view){c->url, c->parser.method, c->owner->model_id};
}

lie_http_stored_connection_view lie_http_stored_connection_borrow(connection *c) {
  return (lie_http_stored_connection_view){
      .owner = c->owner,
      .url = c->url,
      .body = c->body,
      .body_size = c->body_size,
      .request_id_capacity = sizeof(c->request.request_id),
      .method = c->parser.method,
      .steering_enabled = c->owner->steering_enabled,
  };
}

bool lie_http_openai_model_view(connection *c, lie_openai_model_view *out) {
  server *s = c->owner;
  if (!out || !lie_http_backend_ready(s))
    return false;
  lie_core_info info;
  lie_core_snapshot(s->worker, &info);
  *out = (lie_openai_model_view){s->model_id, lie_backend_name(),
                                 info.model.context_tokens,
                                 lie_http_output_policy_limit(s)};
  return true;
}

lie_live_wire_view lie_http_borrow_wire_view(connection *c) {
  return (lie_live_wire_view){
      .request_id = c->request.request_id,
      .reasoning = c->request.output.reasoning,
      .reasoning_bytes = c->request.output.reasoning_bytes,
      .event_token_end = c->request.delivery.event.token_offset + c->request.delivery.event.tokens,
      .options = c->request.stored ? c->request.stored_options : c->request.wire_options,
      .job = c->request.job,
      .logprob_cursor = &c->request.logprob_cursor,
      .responses = c->request.responses,
      .replay = c->request.replay,
      .logprobs = c->request.logprobs,
      .stored = c->request.stored != NULL,
      .store = c->request.stored && c->request.stored_store,
      .background = c->request.stored && c->request.stored_background,
      .multiple_choices = c->request.choices != NULL,
  };
}

char *lie_http_decorate_wire(connection *c, char *owned, bool stream) {
  lie_live_wire_view view = lie_http_borrow_wire_view(c);
  return lie_http_decorate_wire_view(&view, owned, stream);
}
