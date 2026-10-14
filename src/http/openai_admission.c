/* SPDX-License-Identifier: MIT */
#include "openai_request_parse.h"
#include "openai_steering.h"
#include "lie/responses.h"
#include <stdlib.h>

lie_http_openai_parse_status lie_http_openai_request_parse(
    const lie_http_openai_parse_view *view, lie_chat_request *request,
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],
    lie_steering_schedule *plan, char error[256], char **parameter) {
  bool parsed = view->responses
                    ? lie_responses_parse_history_detailed(
                          view->body, view->body_size, view->model_id,
                          view->history, request, error, parameter)
                    : lie_chat_parse_detailed(view->body, view->body_size,
                                              view->model_id, request, error,
                                              parameter);
  if (!parsed)
    return LIE_HTTP_OPENAI_PARSE_INVALID;
  free(*parameter);
  *parameter = NULL;
  if (!lie_http_steering_plan_parse(view->body, view->body_size, view->worker,
                                    request->json_owner, steps, plan)) {
    lie_chat_free(request);
    return LIE_HTTP_OPENAI_PARSE_STEERING_INVALID;
  }
  return LIE_HTTP_OPENAI_PARSE_OK;
}
