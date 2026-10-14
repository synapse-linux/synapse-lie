/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_WIRE_H
#define LIE_HTTP_OPENAI_WIRE_H
#include "lie/chat.h"
#include "lie/records.h"
#include <json-c/json.h>
#include <stdbool.h>

#define LIE_HTTP_MAX_RESPONSE (32u * 1024u * 1024u)

typedef struct connection connection;
typedef struct stored_request stored_request;

/* OpenAI projections borrow request state; the caller retains connection,
 * record and libuv ownership. Returned JSON/options belong to the caller. */
json_object *lie_http_record_calls(lie_record_view *view);
json_object *lie_http_stored_object(stored_request *request);
json_object *lie_http_stored_options(lie_chat_request *request, bool responses);
/* Consumes owned and returns a new owned wire string or NULL. */
char *lie_http_decorate_wire(connection *connection, char *owned, bool stream);
#endif
