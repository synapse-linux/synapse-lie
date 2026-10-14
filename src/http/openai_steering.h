/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STEERING_H
#define LIE_HTTP_OPENAI_STEERING_H

#include "lie/worker.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct connection connection;
typedef struct stored_request stored_request;

/* Parse the optional OpenAI steering extension without owning the request. */
bool lie_http_steering_settings_parse(json_object *row,
                                      lie_steering_settings *settings);
bool lie_http_steering_plan_parse(
    const char *body, size_t body_size, lie_worker *worker, json_object *root,
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],
    lie_steering_schedule *plan);
void lie_http_stored_steering(connection *c, stored_request *request,
                              const char *id, unsigned choice,
                              bool explicit_choice);

#endif
