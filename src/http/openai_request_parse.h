/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_REQUEST_PARSE_H
#define LIE_HTTP_OPENAI_REQUEST_PARSE_H
#include "lie/worker.h"
#include <stdbool.h>
#include <stddef.h>

/* Borrowed only for this synchronous parse; the caller owns the result. */
typedef struct {
  const char *body;
  size_t body_size;
  const char *model_id;
  const lie_core_request *history;
  lie_worker *worker;
  bool responses;
} lie_http_openai_parse_view;

typedef enum {
  LIE_HTTP_OPENAI_PARSE_OK,
  LIE_HTTP_OPENAI_PARSE_INVALID,
  LIE_HTTP_OPENAI_PARSE_STEERING_INVALID
} lie_http_openai_parse_status;

/* On success, the caller releases request with lie_chat_free(). On a steering
 * failure this function releases it. On a parser failure, parameter remains
 * caller-owned for the HTTP error projection. */
lie_http_openai_parse_status lie_http_openai_request_parse(
    const lie_http_openai_parse_view *view, lie_chat_request *request,
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],
    lie_steering_schedule *plan, char error[256], char **parameter);

#endif
