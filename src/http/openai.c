/* SPDX-License-Identifier: MIT */
#include "openai_models.h"
#include "openai_route_api.h"
#include "openai_stored.h"
#include <llhttp.h>
#include <stdlib.h>
#include <string.h>

void lie_http_route_openai(struct connection *c, char *query) {
  lie_openai_route_view view = lie_http_openai_route_view(c);
  if (!strcmp(view.url, "/v1/models") && view.method == HTTP_GET && !query) {
    json_object *j = json_object_new_object(), *data = json_object_new_array();
    json_object_object_add(j, "object", json_object_new_string("list"));
    lie_openai_model_view model;
    if (lie_http_openai_model_view(c, &model))
      json_object_array_add(data, lie_http_openai_model(
                                      model.model_id, model.backend_name,
                                      model.context_tokens,
                                      model.max_output_tokens, false));
    json_object_object_add(j, "data", data);
    char *body = lie_http_json_text(j);
    lie_http_respond(c, 200, "application/json", body);
    free(body);
    return;
  }
  if (!strcmp(view.url, "/v1/chat/completions") &&
      view.method == HTTP_POST && !query) {
    lie_http_openai_submit(c, false);
    return;
  }
  if (!strcmp(view.url, "/v1/responses") && view.method == HTTP_POST &&
      !query) {
    lie_http_openai_submit(c, true);
    return;
  }
  if (lie_http_route_openai_stored(c, query))
    return;
  if (!strncmp(view.url, "/v1/models/", 11) && view.method == HTTP_GET &&
      !query) {
    if (!lie_http_decode_component(view.url + 11) ||
        strcmp(view.url + 11, view.model_id)) {
      lie_http_error_response(c, 404, "model_not_found");
      return;
    }
    lie_openai_model_view model;
    if (!lie_http_openai_model_view(c, &model)) {
      lie_http_error_response(c, 404, "model_not_found");
      return;
    }
    char *body = lie_http_json_text(lie_http_openai_model(
        model.model_id, model.backend_name, model.context_tokens,
        model.max_output_tokens, true));
    lie_http_respond(c, 200, "application/json", body);
    free(body);
    return;
  }
  lie_http_error_response(c, 404, "not_found");
}
