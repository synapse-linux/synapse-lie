/* SPDX-License-Identifier: MIT */
#include "openai_admission.h"
#include "openai_steering.h"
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
  if (c->responses) {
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
          !lie_record_history(prior->record, &history, &history_storage)) {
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
  bool parsed =
      c->responses
          ? lie_responses_parse_history_detailed(
                c->body, c->body_size, s->model_id,
                history_storage ? &history : NULL, &request, error, &parameter)
          : lie_chat_parse_detailed(c->body, c->body_size, s->model_id,
                                    &request, error, &parameter);
  free(history_storage);
  if (!parsed) {
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_INVALID);
    int code = !strcmp(error, "allocation_failed") ? 500 : 400;
    lie_http_error_parameter(
        c, code, error,
        parameter ? "Unsupported request field; see error.param." : NULL,
        parameter);
    free(parameter);
    return false;
  }
  free(parameter);
  lie_steering_step steering_steps[LIE_STEERING_SCHEDULE_MAX] = {0};
  lie_steering_schedule steering_plan = {0};
  if (!lie_http_steering_plan_parse(c->body, c->body_size, s->worker,
                                    request.json_owner, steering_steps,
                                    &steering_plan)) {
    lie_chat_free(&request);
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_INVALID);
    lie_http_error_response(c, 400, "invalid_steering_plan");
    return false;
  }
  c->streaming = request.stream;
  c->include_usage = request.include_usage;
  c->logprobs = request.generation.logprobs != 0;
  c->wire_options = lie_http_stored_options(&request, c->responses);
  if (c->wire_options && !json_object_object_length(c->wire_options)) {
    json_object_put(c->wire_options);
    c->wire_options = NULL;
  }
  c->buffer_tool_turn = request.tool_count != 0 ||
                        request.tool_choice != LIE_TOOLS_AUTO ||
                        (c->logprobs && request.stop_count);
  c->choice_count = request.choices;
  if (!c->streaming || c->buffer_tool_turn || c->responses) {
    c->text = calloc(1, 1);
    c->text_capacity = 1;
    if (!c->text) {
      lie_chat_free(&request);
      lie_http_error_response(c, 500, "allocation_failed");
      return false;
    }
  }
  snprintf(c->request_id, sizeof(c->request_id), "%s%s-%llu",
           c->responses ? "resp_" : "chatcmpl-", s->instance,
           (unsigned long long)++s->request_counter);
  c->created = (int64_t)time(NULL);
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
      c->choice_count > 1
          ? lie_core_submit_choices_steering(
                s->worker, &input, c->choice_count,
                steering_plan.count ? &steering_plan : NULL, &c->choices)
          : lie_core_submit_steering(
                s->worker, &input, steering_plan.count ? &steering_plan : NULL,
                &c->job);
  lie_chat_free(&request);
  if (!result && c->choices)
    c->job = lie_choices_job(c->choices, 0);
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
