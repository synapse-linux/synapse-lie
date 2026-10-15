/* SPDX-License-Identifier: MIT */
#include "openai_admission.h"
#include "openai_request_parse.h"
#include "request_admission.h"
#include "http_transport.h"
#include "stored_admission.h"
#include "stored_lifecycle.h"
#include "request_transport.h"
#include "telemetry.h"
#include "lie/tools.h"
#include <stdlib.h>
#include <string.h>

bool lie_http_admit_chat(struct connection *c) {
  lie_http_admission_view borrowed = lie_http_openai_admission_borrow(c);
  struct server *s = borrowed.owner;
  if(!borrowed.headers_valid){
    lie_http_error_response(c,500,"session_digest_failed");return false;
  }
  if (!lie_http_backend_ready(s)) {
    lie_http_telemetry_reject(s, LIE_HTTP_REJECT_BACKEND);
    lie_http_error_response(c, 503, "backend_unavailable");
    return false;
  }
  lie_core_request history = {0};
  void *history_storage = NULL;
  if (borrowed.request->responses) {
    bool valid = false;
    json_object *root = lie_json_parse(borrowed.body, borrowed.body_size, &valid),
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
      .body = borrowed.body,
      .body_size = borrowed.body_size,
      .model_id = borrowed.model_id,
      .history = history_storage ? &history : NULL,
      .worker = borrowed.worker,
      .responses = borrowed.request->responses};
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
  lie_core_request input;
  lie_generation_policy generation_policy;
  lie_http_request_prepare_status prepared = lie_http_request_prepare(
      borrowed.request, &request, borrowed.worker, borrowed.instance,
      borrowed.request_counter,
      &input, &generation_policy);
  if (prepared != LIE_HTTP_REQUEST_PREPARED) {
    lie_chat_free(&request);
    if (prepared == LIE_HTTP_REQUEST_ALLOCATION_FAILED)
      lie_http_error_response(c, 500, "allocation_failed");
    else if (prepared == LIE_HTTP_REQUEST_OUTPUT_LIMIT)
      lie_http_error_response(c, 400, "max_output_tokens_exceeds_policy");
    else
      lie_http_error_response(c, 503, "backend_unavailable");
    return false;
  }
  lie_http_stored_admission_view stored_view =
      lie_http_stored_admission_borrow(c);
  input.cache.retention=borrowed.cache_context.retention;
  memcpy(input.cache.session_sha,borrowed.cache_context.session_sha,sizeof(input.cache.session_sha));
  if ((request.store || request.background) &&
      !lie_http_stored_prepare(&stored_view, &request, &input,
                               &generation_policy)) {
    lie_chat_free(&request);
    lie_http_error_response(c, 429, "response_store_full");
    return false;
  }
  int result = lie_http_request_submit(borrowed.request, borrowed.worker, &input,
                                       &steering_plan);
  lie_chat_free(&request);
  if (result) {
    lie_http_stored_abort(&stored_view);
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
  if (!lie_http_stored_attach(&stored_view)) {
    lie_http_error_response(c, 429, "response_store_full");
    return false;
  }
  return true;
}
