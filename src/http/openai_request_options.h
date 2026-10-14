/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_REQUEST_OPTIONS_H
#define LIE_HTTP_OPENAI_REQUEST_OPTIONS_H
#include "lie/chat.h"
#include <json-c/json.h>
#include <stdbool.h>

/* Owns the returned JSON object. The parsed request remains caller-owned. */
json_object *lie_http_stored_options(const lie_chat_request *request,
                                     bool responses);

#endif
