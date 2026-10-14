/* SPDX-License-Identifier: MIT */
#include "openai_wire.h"
#include "lie/responses.h"
#include "lie/wire.h"
#include <stdlib.h>
#include <string.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE

json_object *lie_http_assistant_message(const char *text, size_t text_bytes,
                                        const char *reasoning,
                                        size_t reasoning_bytes,
                                        json_object *calls) {
  json_object *message = json_object_new_object();
  if (!message)
    return NULL;
  json_object_object_add(message, "role",
                         json_object_new_string("assistant"));
  json_object_object_add(message, "content",
                         text_bytes || !calls
                             ? json_object_new_string_len(text, (int)text_bytes)
                             : NULL);
  if (reasoning_bytes)
    json_object_object_add(message, "reasoning_content",
                           json_object_new_string_len(reasoning,
                                                      (int)reasoning_bytes));
  if (calls)
    json_object_object_add(message, "tool_calls", json_object_get(calls));
  return message;
}

static void project_options(const lie_live_wire_view *view, json_object *o) {
  if (view->options) {
    json_object_object_foreach(view->options, k, v) {
      if (view->responses || !strcmp(k, "metadata") || !strcmp(k, "user") ||
          !strcmp(k, "service_tier"))
        json_object_object_add(o, k, json_object_get(v));
    }
  }
  if (view->responses && !view->replay) {
    json_object_object_add(
        o, "store", json_object_new_boolean(view->store));
    json_object_object_add(
        o, "background", json_object_new_boolean(view->background));
  }
}
char *lie_http_decorate_wire_view(lie_live_wire_view *view, char *owned,
                                  bool stream) {
  if (!owned)
    return NULL;
  if (view->responses && stream && !view->logprobs &&
      !strncmp(owned, "event: response.output_text.delta\n", 34))
    return owned;
  if (!view->reasoning_bytes && !view->logprobs && !view->stored &&
      !view->options)
    return owned;
  size_t capacity = strlen(owned) + 4096, length = 0;
  char *out = malloc(capacity);
  if (!out) {
    free(owned);
    return NULL;
  }
  const char *p = owned;
  do {
    const char *end = stream ? strstr(p, "\n\n") : p + strlen(p);
    if (!end) {
      free(owned);
      free(out);
      return NULL;
    }
    const char *data = stream ? strstr(p, "data: ") : p;
    size_t prefix = stream ? (size_t)(data ? data + 6 - p : 0) : 0;
    if (!data || data >= end) {
      free(owned);
      free(out);
      return NULL;
    }
    char *raw = strndup(p + prefix, (size_t)(end - p) - prefix);
    json_object *o = raw && raw[0] == '{' ? json_tokener_parse(raw) : NULL;
    if (o) {
      json_object *response = NULL, *choices = NULL, *type = NULL;
      if (json_object_object_get_ex(o, "response", &response))
        project_options(view, response);
      else if (!stream || json_object_object_get_ex(o, "choices", &choices))
        project_options(view, o);
      if (view->reasoning_bytes && !stream) {
        if (view->responses) {
          json_object *status = NULL;
          json_object_object_get_ex(o, "status", &status);
          lie_response_add_reasoning(
              o, view->request_id, view->reasoning, view->reasoning_bytes,
              lie_json_literal(status, "incomplete") ? "incomplete"
                                                     : "completed");
        } else if (json_object_object_get_ex(o, "choices", &choices) &&
                   !view->multiple_choices)
          for (size_t i = 0; i < json_object_array_length(choices); ++i) {
            json_object *message = NULL;
            json_object_object_get_ex(json_object_array_get_idx(choices, i),
                                      "message", &message);
            if (message)
              json_object_object_add(
                  message, "reasoning_content",
                  json_object_new_string_len(view->reasoning,
                                             (int)view->reasoning_bytes));
          }
      }
      if (view->logprobs && view->job) {
        lie_job_info info;
        lie_job_snapshot(view->job, &info);
        size_t offset = stream ? *view->logprob_cursor : 0,
               count = stream ? view->event_token_end : info.output_tokens;
        if (count < offset)
          count = offset;
        count -= offset;
        if (choices || json_object_object_get_ex(o, "choices", &choices)) {
          for (size_t i = 0; i < json_object_array_length(choices); ++i) {
            json_object *choice = json_object_array_get_idx(choices, i),
                        *message = NULL, *content = NULL, *calls = NULL;
            json_object_object_get_ex(choice, stream ? "delta" : "message",
                                      &message);
            json_object_object_get_ex(message, "content", &content);
            json_object_object_get_ex(message, "tool_calls", &calls);
            if (content && json_object_get_string_len(content) && !calls) {
              json_object *logs = lie_wire_logprobs(view->job, offset, count);
              json_object *logobj = json_object_new_object();
              json_object_object_add(logobj, "content", logs);
              json_object_object_add(logobj, "refusal", NULL);
              json_object_object_add(choice, "logprobs", logobj);
              if (stream)
                *view->logprob_cursor += count;
            } else
              json_object_object_add(choice, "logprobs", NULL);
          }
        }
        if (view->responses) {
          json_object_object_get_ex(o, "type", &type);
          if (type && lie_json_literal(type, "response.output_text.delta")) {
            json_object_object_add(o, "logprobs",
                                   lie_wire_logprobs(view->job, offset, count));
            *view->logprob_cursor += count;
          }
          json_object *target = response  ? response
                                : !stream ? o
                                          : NULL,
                      *output = NULL;
          if (target && json_object_object_get_ex(target, "output", &output))
            for (size_t i = 0; i < json_object_array_length(output); ++i) {
              json_object *item = json_object_array_get_idx(output, i),
                          *parts = NULL;
              if (json_object_object_get_ex(item, "content", &parts))
                for (size_t k = 0; k < json_object_array_length(parts); ++k)
                  if (lie_http_wire_is_output_text(json_object_array_get_idx(parts, k)))
                    json_object_object_add(
                        json_object_array_get_idx(parts, k), "logprobs",
                        lie_wire_logprobs(view->job, 0, info.output_tokens));
            }
        }
      }
      free(raw);
      raw = strdup(json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN));
      json_object_put(o);
    }
    if (!raw) {
      free(owned);
      free(out);
      return NULL;
    }
    size_t n = strlen(raw) + prefix + (stream ? 2 : 0);
    if (n > MAX_RESPONSE - length) {
      free(raw);
      free(owned);
      free(out);
      return NULL;
    }
    if (length + n + 1 > capacity) {
      capacity = length + n + 4096;
      char *next = realloc(out, capacity);
      if (!next) {
        free(raw);
        free(owned);
        free(out);
        return NULL;
      }
      out = next;
    }
    memcpy(out + length, p, prefix);
    length += prefix;
    memcpy(out + length, raw, strlen(raw));
    length += strlen(raw);
    free(raw);
    if (stream) {
      memcpy(out + length, "\n\n", 2);
      length += 2;
    }
    p = stream ? end + 2 : end;
  } while (*p);
  out[length] = 0;
  free(owned);
  return out;
}
