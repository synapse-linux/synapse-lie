/* SPDX-License-Identifier: MIT */
#include "response.h"
#include "json_text.h"
#include "openai_wire.h"
#include "lie/tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE
#define MAX_TEXT MAX_RESPONSE /* Independent byte bound; storage grows on demand. */

bool lie_http_output_state_init(lie_http_output_state *state) {
  state->text = calloc(1, 1);
  if (!state->text)
    return false;
  state->text_capacity = 1;
  return true;
}
void lie_http_output_state_dispose(lie_http_output_state *state) {
  free(state->text);
  free(state->reasoning);
  json_object_put(state->calls);
  *state = (lie_http_output_state){0};
}

static bool output_append(char **p, size_t *capacity, size_t *used,
                          const char *text, size_t bytes) {
  if (bytes > MAX_TEXT - *used)
    return false;
  size_t want = *used + bytes + 1;
  if (want > *capacity) {
    size_t next = *capacity ? *capacity : 4096;
    while (next < want)
      next *= 2;
    if (next > MAX_TEXT + 1)
      next = MAX_TEXT + 1;
    char *q = realloc(*p, next);
    if (!q)
      return false;
    *p = q;
    *capacity = next;
  }
  if (bytes)
    memcpy(*p + *used, text, bytes);
  *used += bytes;
  (*p)[*used] = 0;
  return true;
}
bool lie_http_output_text(lie_http_output_state *state, const char *text,
                          size_t bytes) {
  return output_append(&state->text, &state->text_capacity, &state->text_bytes,
                       text, bytes);
}
bool lie_http_output_reasoning(lie_http_output_state *state, const char *text,
                               size_t bytes) {
  return output_append(&state->reasoning, &state->reasoning_capacity,
                       &state->reasoning_bytes, text, bytes);
}
bool lie_http_output_call(lie_http_output_state *state,
                          const lie_output_call *call) {
  json_object *value = lie_output_call_json(call);
  if (!value)
    return false;
  if (!state->calls)
    state->calls = json_object_new_array();
  if (!state->calls || json_object_array_add(state->calls, value)) {
    json_object_put(value);
    return false;
  }
  return true;
}
bool lie_http_output_apply(lie_http_output_state *state, const lie_event *event,
                           bool retain_text) {
  switch (event->kind) {
  case LIE_EVENT_PROGRESS:
  case LIE_EVENT_TOOL_START:
  case LIE_EVENT_TOOL_ARGUMENT_DELTA:
    return true;
  case LIE_EVENT_REASONING:
    return lie_http_output_reasoning(state, event->text, event->bytes);
  case LIE_EVENT_TOOL_CALL:
    return lie_http_output_call(state, event->call);
  case LIE_EVENT_TEXT:
  case LIE_EVENT_TURN_END:
    return !retain_text || lie_http_output_text(state, event->text, event->bytes);
  default:
    /* The previous pumps treated an unfamiliar kind as text. Keep that
     * behavior until the event ABI defines a different transition. */
    return !retain_text || lie_http_output_text(state, event->text, event->bytes);
  }
}
char *lie_http_json_text(json_object *j) {
    char *s = strdup(json_object_to_json_string_ext(j, JSON_C_TO_STRING_PLAIN));
    json_object_put(j); return s;
}
const char *lie_http_status_reason(int code) {
  switch (code) {
  case 200:
    return "OK";
  case 202:
    return "Accepted";
  case 501:
    return "Not Implemented";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 409:
    return "Conflict";
  case 405:
    return "Method Not Allowed";
  case 408:
    return "Request Timeout";
  case 413:
    return "Content Too Large";
  case 431:
    return "Request Header Fields Too Large";
  case 429:
    return "Too Many Requests";
  case 500:
    return "Internal Server Error";
  case 502:
    return "Bad Gateway";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}
char *lie_http_response_format(int code, const char *type, const char *body,
                               size_t *bytes) {
  size_t length = strlen(body), cap = length + 512;
  char *response = malloc(cap);
  if (!response)
    return NULL;
  int h = snprintf(
      response, cap,
      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: "
      "%zu\r\nConnection: close\r\nCache-Control: "
      "no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: "
      "default-src 'none'; style-src 'unsafe-inline'; script-src "
      "'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'\r\n\r\n",
      code, lie_http_status_reason(code), type, length);
  if (h < 0 || (size_t)h >= cap || length >= cap - (size_t)h) {
    free(response);
    return NULL;
  }
  memcpy(response + h, body, length);
  *bytes = (size_t)h + length;
  return response;
}
char *lie_http_error_body(int code, const char *key, const char *message,
                          const char *parameter) {
    if (!message) message = lie_http_status_reason(code);
    /* Keep the core's diagnostic stable, but expose the context error that
     * OpenAI-compatible clients use to enter their context recovery path.
     * Never reclassify backend/retirement failures or unrelated bad requests. */
    if (code == 400 && key && !strcmp(key, "invalid_request") &&
        !strcmp(message, "context_budget_exceeded")) {
      key = "context_length_exceeded";
      message = "Context length exceeded: request exceeds the available context "
                "size (context_budget_exceeded).";
    }
    json_object *j=json_object_new_object(), *e=json_object_new_object();
    json_object_object_add(e,"type",json_object_new_string(code>=500?"server_error":"invalid_request_error"));
    json_object_object_add(e,"param",parameter?json_object_new_string(parameter):NULL);
    json_object_object_add(e,"code",json_object_new_string(key));
    json_object_object_add(e,"message",json_object_new_string(message));
    json_object_object_add(j,"error",e);
    return lie_http_json_text(j);
}
char *lie_http_wire_join(char *a, char *b) {
  if (!a || !b) {
    free(a);
    free(b);
    return NULL;
  }
  size_t n = strlen(a), m = strlen(b);
  char *out = m <= MAX_RESPONSE - n ? malloc(n + m + 1) : NULL;
  if (out) {
    memcpy(out, a, n);
    memcpy(out + n, b, m + 1);
  }
  free(a);
  free(b);
  return out;
}
