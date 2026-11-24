/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_RESPONSE_H
#define LIE_HTTP_RESPONSE_H
#include <stddef.h>
#include <stdbool.h>
#include <json-c/json.h>
#include "lie/events.h"

/* One request/choice owns its accumulated output until the transport retires
 * it. Streaming cursor and wire-format state remain with the connection. */
typedef struct lie_http_output_state {
  char *text, *reasoning;
  size_t text_bytes, text_capacity, reasoning_bytes, reasoning_capacity;
  json_object *calls;
  bool semantic_streamed;
} lie_http_output_state;

bool lie_http_output_state_init(lie_http_output_state *state);
void lie_http_output_state_dispose(lie_http_output_state *state);
/* Copies a borrowed event payload before its output-credit loan is released.
 * The state owns the resulting text and JSON call references. */
bool lie_http_output_text(lie_http_output_state *state, const char *text,
                          size_t bytes);
bool lie_http_output_reasoning(lie_http_output_state *state, const char *text,
                               size_t bytes);
bool lie_http_output_call(lie_http_output_state *state,
                          const lie_output_call *call);
/* Apply one borrowed core event to the owned output. Live Chat streaming may
 * omit text copies when it emits each text delta immediately; Responses and
 * buffered output retain them for terminal projection. Wire formatting and
 * event-credit release remain with the caller. */
bool lie_http_output_apply(lie_http_output_state *state, const lie_event *event,
                           bool retain_text);

/* Pure response projection. The transport owns writes and connection state. */
const char *lie_http_status_reason(int code);
char *lie_http_response_format(int code, const char *type, const char *body,
                               size_t *bytes);
/* key is a non-null error identifier; message and parameter may be null. */
char *lie_http_error_body(int code, const char *key, const char *message,
                          const char *parameter);

#endif
