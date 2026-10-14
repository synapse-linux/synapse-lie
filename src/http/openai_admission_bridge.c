/* SPDX-License-Identifier: MIT */
#include "openai_admission.h"
#include "openai_request_parse.h"
#include "openai_request_options.h"
#include "stored_admission.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

bool lie_http_admit_chat(connection *c) {
  server *s = c->owner;
  if (!lie_http_backend_ready(s)) {
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_BACKEND);
    lie_http_error_response(c, 503, "backend_unavailable");
    return false;
  }
  lie_core_request history = {0};
  void *history_storage = NULL;
  if (c->request.responses) {
    bool valid = false;
    json_object *root = lie_json_parse(c->body, c->body_size, &valid),
                *previous = NULL;
    if (valid &&
        json_object_object_get_ex(root, "previous_response_id", &previous) &&
        previous) {
      if (!lie_json_text(previous)) {
        json_object_put(root);
        lie_http_error_response(c, 400, "invalid_previous_response_id");
        return false;
      }
      stored_request *prior =
          lie_http_stored_find(s, json_object_get_string(previous), true);
      if (!prior ||
          !lie_http_stored_history(prior, &history, &history_storage)) {
        json_object_put(root);
        lie_http_error_response(c, 400, "previous_response_unavailable");
        return false;
      }
    }
    json_object_put(root);
  }
  lie_chat_request request;
  char error[256];
  char *parameter = NULL;
  lie_steering_step steering_steps[LIE_STEERING_SCHEDULE_MAX] = {0};
  lie_steering_schedule steering_plan = {0};
  const lie_http_openai_parse_view view = {
      .body = c->body,
      .body_size = c->body_size,
      .model_id = s->model_id,
      .history = history_storage ? &history : NULL,
      .worker = s->worker,
      .responses = c->request.responses};
  lie_http_openai_parse_status parsed = lie_http_openai_request_parse(
      &view, &request, steering_steps, &steering_plan, error, &parameter);
  free(history_storage);
  if (parsed == LIE_HTTP_OPENAI_PARSE_INVALID) {
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_INVALID);
    int code = !strcmp(error, "allocation_failed") ? 500 : 400;
    lie_http_error_parameter(
        c, code, error,
        parameter ? "Unsupported request field; see error.param." : NULL,
        parameter);
    free(parameter);
    return false;
  }
  if (parsed == LIE_HTTP_OPENAI_PARSE_STEERING_INVALID) {
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_INVALID);
    lie_http_error_response(c, 400, "invalid_steering_plan");
    return false;
  }
  c->request.streaming = request.stream;
  c->request.include_usage = request.include_usage;
  c->request.logprobs = request.generation.logprobs != 0;
  c->request.wire_options = lie_http_stored_options(&request, c->request.responses);
  if (c->request.wire_options && !json_object_object_length(c->request.wire_options)) {
    json_object_put(c->request.wire_options);
    c->request.wire_options = NULL;
  }
  c->request.buffer_tool_turn = request.tool_count != 0 ||
                        request.tool_choice != LIE_TOOLS_AUTO ||
                        (c->request.logprobs && request.stop_count);
  c->request.choice_count = request.choices;
  if (!c->request.streaming || c->request.buffer_tool_turn || c->request.responses) {
    if (!lie_http_output_state_init(&c->request.output)) {
      lie_chat_free(&request);
      lie_http_error_response(c, 500, "allocation_failed");
      return false;
    }
  }
  snprintf(c->request.request_id, sizeof(c->request.request_id), "%s%s-%llu",
           c->request.responses ? "resp_" : "chatcmpl-", s->instance,
           (unsigned long long)++s->request_counter);
  c->request.created = (int64_t)time(NULL);
  lie_core_request input;
  lie_chat_core_request(&request, &input);
  lie_generation_policy generation_policy;
  lie_generation_policy_init(&generation_policy);
  if (lie_core_generation_policy_snapshot(s->worker, &generation_policy,
                                          NULL) != LIE_OK) {
    lie_chat_free(&request);
    lie_http_error_response(c, 503, "backend_unavailable");
    return false;
  }
  if (request.max_tokens > generation_policy.max_output_tokens) {
    lie_chat_free(&request);
    lie_http_error_response(c, 400, "max_output_tokens_exceeds_policy");
    return false;
  }
  if ((request.store || request.background) &&
      !lie_http_stored_prepare(c, &request, &input, &generation_policy)) {
    lie_chat_free(&request);
    lie_http_error_response(c, 429, "response_store_full");
    return false;
  }
  int result =
      c->request.choice_count > 1
          ? lie_core_submit_choices_steering(
                s->worker, &input, c->request.choice_count,
                steering_plan.count ? &steering_plan : NULL, &c->request.choices)
          : lie_core_submit_steering(
                s->worker, &input, steering_plan.count ? &steering_plan : NULL,
                &c->request.job);
  lie_chat_free(&request);
  if (!result && c->request.choices)
    c->request.job = lie_choices_job(c->request.choices, 0);
  if (result) {
    lie_http_stored_abort(c);
    lie_http_telemetry_reject(s, result == 2 ? LIE_HTTP_REJECT_CAPACITY
                                             : LIE_HTTP_REJECT_BACKEND);
    lie_http_error_response(c,
                            result == 2   ? 429
                            : result == 3 ? 400
                                          : 503,
                            result == 2   ? "queue_full"
                            : result == 3 ? "invalid_request"
                                          : "backend_unavailable");
    return false;
  }
  if (!lie_http_stored_attach(c)) {
    lie_http_error_response(c, 429, "response_store_full");
    return false;
  }
  return true;
}
