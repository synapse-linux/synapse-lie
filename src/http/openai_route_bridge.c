/* SPDX-License-Identifier: MIT */
#include "openai_route_api.h"
#include "server_internal.h"

lie_openai_route_view lie_http_openai_route_view(connection *c) {
  return (lie_openai_route_view){c->url, c->parser.method, c->owner->model_id};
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

void lie_http_openai_submit(connection *c, bool responses) {
  c->responses = responses;
  lie_http_submit_chat(c);
}
