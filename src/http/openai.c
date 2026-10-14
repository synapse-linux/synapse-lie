/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "openai_stored.h"
#include "openai_models.h"
#include <stdlib.h>
#include <string.h>

void lie_http_route_openai(connection *c, char *query) {
  server *s = c->owner;
    if (!strcmp(c->url, "/v1/models") && c->parser.method == HTTP_GET &&
        !query) {
      json_object *j = json_object_new_object(),
                  *data = json_object_new_array();
      json_object_object_add(j, "object", json_object_new_string("list"));
      if (lie_http_backend_ready(s)) {
        lie_core_info info;
        lie_core_snapshot(s->worker, &info);
        json_object_array_add(
            data, lie_http_openai_model(
                      s->model_id, lie_backend_name(),
                      info.model.context_tokens,
                      lie_http_output_policy_limit(s), false));
      }
      json_object_object_add(j, "data", data);
      char *body = lie_http_json_text(j);
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return;
    }
    if (!strcmp(c->url, "/v1/chat/completions") &&
        c->parser.method == HTTP_POST && !query) {
      lie_http_submit_chat(c);
      return;
    }
    if (!strcmp(c->url, "/v1/responses") && c->parser.method == HTTP_POST &&
        !query) {
      c->responses = true;
      lie_http_submit_chat(c);
      return;
    }
    if (lie_http_route_openai_stored(c, query))
      return;
    if (!strncmp(c->url, "/v1/models/", 11) && c->parser.method == HTTP_GET &&
        !query) {
      if (!lie_http_decode_component(c->url + 11) || strcmp(c->url + 11, s->model_id) ||
          !lie_http_backend_ready(s)) {
        lie_http_error_response(c, 404, "model_not_found");
        return;
      }
      lie_core_info info;
      lie_core_snapshot(s->worker, &info);
      char *body = lie_http_json_text(
          lie_http_openai_model(s->model_id, lie_backend_name(),
                                info.model.context_tokens,
                                lie_http_output_policy_limit(s), true));
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return;
    }
    lie_http_error_response(c, 404, "not_found");
    return;
}
