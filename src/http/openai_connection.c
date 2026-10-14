/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "openai_route_api.h"
#include "openai_stored.h"
#include "lie/model_config.h"

lie_openai_route_view lie_http_openai_route_view(connection *c) {
  return (lie_openai_route_view){c->url, c->parser.method, c->owner->model_id};
}

lie_http_stored_connection_view lie_http_stored_connection_borrow(connection *c) {
  return (lie_http_stored_connection_view){
      .owner = c->owner,
      .url = c->url,
      .body = c->body,
      .body_size = c->body_size,
      .request_id_capacity = sizeof(c->request_id),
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

char *lie_http_decorate_wire(connection *c, char *owned, bool stream) {
  lie_live_wire_view view = {
      .request_id = c->request_id,
      .reasoning = c->output.reasoning,
      .reasoning_bytes = c->output.reasoning_bytes,
      .event_token_end = c->delivery.event.token_offset + c->delivery.event.tokens,
      .options = c->stored ? c->stored_options : c->wire_options,
      .job = c->job,
      .logprob_cursor = &c->logprob_cursor,
      .responses = c->responses,
      .replay = c->replay,
      .logprobs = c->logprobs,
      .stored = c->stored != NULL,
      .store = c->stored && c->stored_store,
      .background = c->stored && c->stored_background,
      .multiple_choices = c->choices != NULL,
  };
  return lie_http_decorate_wire_view(&view, owned, stream);
}
