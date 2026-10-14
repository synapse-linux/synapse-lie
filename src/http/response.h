/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_RESPONSE_H
#define LIE_HTTP_RESPONSE_H
#include <stddef.h>
#include <stdbool.h>
#include <json-c/json.h>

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

/* Pure response projection. The transport owns writes and connection state. */
const char *lie_http_status_reason(int code);
char *lie_http_response_format(int code, const char *type, const char *body,
                               size_t *bytes);
char *lie_http_error_body(int code, const char *key, const char *message,
                          const char *parameter);

#endif
