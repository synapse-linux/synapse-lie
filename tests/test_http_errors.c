/* SPDX-License-Identifier: MIT */
/* Actual C HTTP serialization only; no model, client SDK or recovery claim. */
#include "../src/http/response.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct error_case {
  int status;
  const char *key, *message, *parameter;
  const char *expected_key, *expected_message;
} error_case;

static void text_field(json_object *object, const char *name,
                       const char *expected) {
  json_object *value = NULL;
  assert(json_object_object_get_ex(object, name, &value));
  if (expected) {
    assert(json_object_is_type(value, json_type_string));
    assert(!strcmp(json_object_get_string(value), expected));
  } else {
    assert(!value || json_object_is_type(value, json_type_null));
  }
}

static const char *find_bytes(const char *haystack, size_t bytes,
                              const char *needle) {
  size_t n = strlen(needle);
  if (n > bytes)
    return NULL;
  for (size_t i = 0; i <= bytes - n; ++i)
    if (!memcmp(haystack + i, needle, n))
      return haystack + i;
  return NULL;
}

int main(void) {
  const char *context_message =
      "Context length exceeded: request exceeds the available context size "
      "(context_budget_exceeded).";
  const error_case cases[] = {
      {400, "invalid_request", "context_budget_exceeded", NULL,
       "context_length_exceeded", context_message},
      {400, "invalid_request", "context_budget_exceeded", "messages",
       "context_length_exceeded", context_message},
      {400, "invalid_request", "invalid_tool_choice", "tool_choice",
       "invalid_request", "invalid_tool_choice"},
      {400, "invalid_tool_output", "output does not match the tool schema", NULL,
       "invalid_tool_output", "output does not match the tool schema"},
      {400, "invalid_request", "context_budget_exceeded_extra", NULL,
       "invalid_request", "context_budget_exceeded_extra"},
      {400, "invalid_request", "prefix context_budget_exceeded", NULL,
       "invalid_request", "prefix context_budget_exceeded"},
      {400, "invalid_request", "context_budget_exceeded; close: synthetic_vision_close_failure", NULL,
       "invalid_request", "context_budget_exceeded; close: synthetic_vision_close_failure"},
      {503, "inference_failed", "context_budget_exceeded", NULL,
       "inference_failed", "context_budget_exceeded"},
      {503, "inference_failed", "context_budget_exceeded; close: synthetic_vision_close_failure", NULL,
       "inference_failed", "context_budget_exceeded; close: synthetic_vision_close_failure"},
      {503, "invalid_request", "context_budget_exceeded", NULL,
       "invalid_request", "context_budget_exceeded"},
      {429, "invalid_request", "context_budget_exceeded", NULL,
       "invalid_request", "context_budget_exceeded"},
      {400, "other_error", "context_budget_exceeded", NULL,
       "other_error", "context_budget_exceeded"},
      {400, "", "context_budget_exceeded", NULL,
       "", "context_budget_exceeded"},
      {400, "invalid_request", NULL, NULL, "invalid_request", "Bad Request"},
      {503, "inference_failed", NULL, NULL, "inference_failed", "Service Unavailable"},
      {400, "invalid_request", "quoted \"message\"\nwith newline", "messages[0]",
       "invalid_request", "quoted \"message\"\nwith newline"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const error_case *c = &cases[i];
    char *body = lie_http_error_body(c->status, c->key, c->message, c->parameter);
    assert(body);
    json_object *root = json_tokener_parse(body), *error = NULL;
    assert(root && json_object_object_get_ex(root, "error", &error));
    assert(json_object_is_type(error, json_type_object));
    text_field(error, "type", c->status >= 500 ? "server_error" : "invalid_request_error");
    text_field(error, "param", c->parameter);
    text_field(error, "code", c->expected_key);
    text_field(error, "message", c->expected_message);
    size_t bytes = 0;
    char *wire = lie_http_response_format(c->status, "application/json", body, &bytes);
    assert(wire && bytes > 0); /* The transport buffer is byte-counted. */
    char status[80], length[80];
    snprintf(status, sizeof(status), "HTTP/1.1 %d %s\r\n", c->status,
             lie_http_status_reason(c->status));
    snprintf(length, sizeof(length), "Content-Length: %zu\r\n", strlen(body));
    assert(bytes >= strlen(status) && !memcmp(wire, status, strlen(status)));
    assert(find_bytes(wire, bytes, length));
    const char *payload = find_bytes(wire, bytes, "\r\n\r\n");
    assert(payload && bytes - (size_t)(payload + 4 - wire) == strlen(body));
    assert(!memcmp(payload + 4, body, strlen(body)));
    printf("{\"case\":%zu,\"status\":%d,\"body\":%s}\n", i, c->status, body);
    free(wire);
    json_object_put(root);
    free(body);
  }
  fprintf(stderr, "HTTP error classification and framing: 16 cases PASS; CPU only\n");
  return 0;
}
