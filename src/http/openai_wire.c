/* SPDX-License-Identifier: MIT */
#include "openai_wire.h"
#include "server_internal.h"
#include "../output_json.h"
#include <stdlib.h>
#include <string.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE

static bool is_output_text(json_object *part) {
  json_object *type = NULL;
  return json_object_object_get_ex(part, "type", &type) &&
         lie_json_literal(type, "output_text");
}

json_object *lie_http_record_calls(lie_record_view *v) {
  if (!v->call_count)
    return NULL;
  json_object *calls = json_object_new_array();
  for (size_t i = 0; i < v->call_count; ++i) {
    json_object *call = lie_output_call_json(&v->calls[i]);
    if (!call) {
      json_object_put(calls);
      return NULL;
    }
    json_object_array_add(calls, call);
  }
  return calls;
}
json_object *lie_http_stored_object(stored_request *r) {
  if (r->completion) {
    json_object *metadata = NULL;
    if (json_object_object_get_ex(r->options, "metadata", &metadata))
      json_object_object_add(r->completion, "metadata",
                             json_object_get(metadata));
    return json_object_get(r->completion);
  }
  lie_record_view v;
  lie_record_snapshot(r->record, &v);
  json_object *calls = lie_http_record_calls(&v), *object = NULL;
  if (r->responses) {
    object = lie_response_object(v.id, r->owner->model_id, v.created, v.text,
                                 v.bytes, calls, v.done ? &v.info : NULL);
    if (v.done &&
        (v.info.finish == LIE_FINISH_STOP ||
         v.info.finish == LIE_FINISH_LENGTH) &&
        (v.reasoning_bytes || v.info.reasoning_tokens))
      lie_response_add_reasoning(
          object, v.id, v.reasoning_content, v.reasoning_bytes,
          v.info.finish == LIE_FINISH_LENGTH ? "incomplete" : "completed");
  } else if (v.done && (v.info.finish == LIE_FINISH_STOP ||
                        v.info.finish == LIE_FINISH_LENGTH)) {
    json_object *message = json_object_new_object();
    json_object_object_add(message, "role",
                           json_object_new_string("assistant"));
    json_object_object_add(
        message, "content",
        v.bytes || !calls ? json_object_new_string_len(v.text, (int)v.bytes)
                          : NULL);
    if (v.reasoning_bytes)
      json_object_object_add(message, "reasoning_content",
                             json_object_new_string_len(
                                 v.reasoning_content, (int)v.reasoning_bytes));
    if (calls)
      json_object_object_add(message, "tool_calls", json_object_get(calls));
    char *text = lie_wire_message(v.id, r->owner->model_id, v.created, message,
                                  &v.info, false, false);
    json_object_put(message);
    if (text) {
      object = json_tokener_parse(text);
      free(text);
    }
  }
  json_object_put(calls);
  if (!object)
    return NULL;
  if (v.done && lie_record_input(r->record)->generation.logprobs) {
    json_object *output = NULL;
    if (r->responses && json_object_object_get_ex(object, "output", &output)) {
      for (size_t i = 0; i < json_object_array_length(output); ++i) {
        json_object *parts = NULL;
        if (json_object_object_get_ex(json_object_array_get_idx(output, i),
                                      "content", &parts))
          for (size_t k = 0; k < json_object_array_length(parts); ++k)
            if (is_output_text(json_object_array_get_idx(parts, k)))
              json_object_object_add(
                  json_object_array_get_idx(parts, k), "logprobs",
                  lie_wire_logprobs(lie_record_job(r->record), 0,
                                    v.info.output_tokens));
      }
    } else if (!r->responses && !calls &&
               json_object_object_get_ex(object, "choices", &output)) {
      json_object *logs = json_object_new_object();
      json_object_object_add(logs, "content",
                             lie_wire_logprobs(lie_record_job(r->record), 0,
                                               v.info.output_tokens));
      json_object_object_add(logs, "refusal", NULL);
      json_object_object_add(json_object_array_get_idx(output, 0), "logprobs",
                             logs);
    }
  }
  json_object_object_foreach(r->options, k, x)
      json_object_object_add(object, k, json_object_get(x));
  json_object_object_add(object, "store", json_object_new_boolean(r->store));
  if (r->responses)
    json_object_object_add(object, "background",
                           json_object_new_boolean(r->background));
  return object;
}

json_object *lie_http_stored_options(lie_chat_request *request, bool responses) {
  json_object *root = request->json_owner, *options = json_object_new_object(),
              *source = NULL;
  if (responses) {
    json_object_object_get_ex(root, "lie_response", &source);
    root = source;
  }
  const char *keys[] = {"instructions",
                        "previous_response_id",
                        "metadata",
                        "temperature",
                        "top_k",
                        "min_p",
                        "seed",
                        "frequency_penalty",
                        "presence_penalty",
                        "top_p",
                        "max_output_tokens",
                        "text",
                        "tools",
                        "tool_choice",
                        "parallel_tool_calls",
                        "user",
                        "safety_identifier",
                        "service_tier",
                        "reasoning",
                        "chat_template_kwargs",
                        "reasoning_effort", "reasoning_budget"};
  for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); ++i) {
    if (!responses && strcmp(keys[i], "metadata") && strcmp(keys[i], "user") &&
        strcmp(keys[i], "service_tier"))
      continue;
    json_object *v = NULL;
    if (json_object_object_get_ex(root, keys[i], &v) &&
        (v || strcmp(keys[i], "max_output_tokens")))
      json_object_object_add(options, keys[i], json_object_get(v));
  }
  json_object *tier = NULL;
  if (json_object_object_get_ex(options, "service_tier", &tier))
    json_object_object_add(options, "service_tier",
                           json_object_new_string("default"));
  return options;
}
static void project_options(connection *c, json_object *o) {
  json_object *options = c->stored ? c->stored->options : c->wire_options;
  if (options) {
    json_object_object_foreach(options, k, v) {
      if (c->responses || !strcmp(k, "metadata") || !strcmp(k, "user") ||
          !strcmp(k, "service_tier"))
        json_object_object_add(o, k, json_object_get(v));
    }
  }
  if (c->responses && !c->replay) {
    json_object_object_add(
        o, "store", json_object_new_boolean(c->stored && c->stored->store));
    json_object_object_add(
        o, "background",
        json_object_new_boolean(c->stored && c->stored->background));
  }
}
char *lie_http_decorate_wire(connection *c, char *owned, bool stream) {
  if (!owned)
    return NULL;
  if (c->responses && stream && !c->logprobs &&
      !strncmp(owned, "event: response.output_text.delta\n", 34))
    return owned;
  if (!c->reasoning_bytes && !c->logprobs && !c->stored && !c->wire_options)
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
        project_options(c, response);
      else if (!stream || json_object_object_get_ex(o, "choices", &choices))
        project_options(c, o);
      if (c->reasoning_bytes && !stream) {
        if (c->responses) {
          json_object *status = NULL;
          json_object_object_get_ex(o, "status", &status);
          lie_response_add_reasoning(
              o, c->request_id, c->reasoning, c->reasoning_bytes,
              lie_json_literal(status, "incomplete") ? "incomplete"
                                                     : "completed");
        } else if (json_object_object_get_ex(o, "choices", &choices) &&
                   !c->choices)
          for (size_t i = 0; i < json_object_array_length(choices); ++i) {
            json_object *message = NULL;
            json_object_object_get_ex(json_object_array_get_idx(choices, i),
                                      "message", &message);
            if (message)
              json_object_object_add(
                  message, "reasoning_content",
                  json_object_new_string_len(c->reasoning,
                                             (int)c->reasoning_bytes));
          }
      }
      if (c->logprobs && c->job) {
        lie_job_info info;
        lie_job_snapshot(c->job, &info);
        size_t offset = stream ? c->logprob_cursor : 0,
               count = stream
                           ? (size_t)(c->event.token_offset + c->event.tokens)
                           : info.output_tokens;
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
              json_object *logs = lie_wire_logprobs(c->job, offset, count);
              json_object *logobj = json_object_new_object();
              json_object_object_add(logobj, "content", logs);
              json_object_object_add(logobj, "refusal", NULL);
              json_object_object_add(choice, "logprobs", logobj);
              if (stream)
                c->logprob_cursor += count;
            } else
              json_object_object_add(choice, "logprobs", NULL);
          }
        }
        if (c->responses) {
          json_object_object_get_ex(o, "type", &type);
          if (type && lie_json_literal(type, "response.output_text.delta")) {
            json_object_object_add(o, "logprobs",
                                   lie_wire_logprobs(c->job, offset, count));
            c->logprob_cursor += count;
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
                  if (is_output_text(json_object_array_get_idx(parts, k)))
                    json_object_object_add(
                        json_object_array_get_idx(parts, k), "logprobs",
                        lie_wire_logprobs(c->job, 0, info.output_tokens));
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
