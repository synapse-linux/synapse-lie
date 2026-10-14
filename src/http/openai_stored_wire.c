/* SPDX-License-Identifier: MIT */
#include "openai_stored_wire.h"
#include "lie/responses.h"
#include "lie/wire.h"
#include <stdlib.h>
#include <string.h>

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
json_object *lie_http_project_stored(const lie_stored_wire_view *wire) {
  if (wire->completion) {
    json_object *metadata = NULL;
    if (json_object_object_get_ex(wire->options, "metadata", &metadata))
      json_object_object_add(wire->completion, "metadata",
                             json_object_get(metadata));
    return json_object_get(wire->completion);
  }
  lie_record_view v;
  lie_record_snapshot(wire->record, &v);
  json_object *calls = lie_http_record_calls(&v), *object = NULL;
  if (wire->responses) {
    object = lie_response_object(v.id, wire->model_id, v.created, v.text,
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
    char *text = lie_wire_message(v.id, wire->model_id, v.created, message,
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
  if (v.done && lie_record_input(wire->record)->generation.logprobs) {
    json_object *output = NULL;
    if (wire->responses &&
        json_object_object_get_ex(object, "output", &output)) {
      for (size_t i = 0; i < json_object_array_length(output); ++i) {
        json_object *parts = NULL;
        if (json_object_object_get_ex(json_object_array_get_idx(output, i),
                                      "content", &parts))
          for (size_t k = 0; k < json_object_array_length(parts); ++k)
            if (lie_http_wire_is_output_text(
                    json_object_array_get_idx(parts, k)))
              json_object_object_add(
                  json_object_array_get_idx(parts, k), "logprobs",
                  lie_wire_logprobs(lie_record_job(wire->record), 0,
                                    v.info.output_tokens));
      }
    } else if (!wire->responses && !calls &&
               json_object_object_get_ex(object, "choices", &output)) {
      json_object *logs = json_object_new_object();
      json_object_object_add(logs, "content",
                             lie_wire_logprobs(lie_record_job(wire->record), 0,
                                               v.info.output_tokens));
      json_object_object_add(logs, "refusal", NULL);
      json_object_object_add(json_object_array_get_idx(output, 0), "logprobs",
                             logs);
    }
  }
  json_object_object_foreach(wire->options, k, x)
      json_object_object_add(object, k, json_object_get(x));
  json_object_object_add(object, "store", json_object_new_boolean(wire->store));
  if (wire->responses)
    json_object_object_add(object, "background",
                           json_object_new_boolean(wire->background));
  return object;
}

json_object *lie_http_stored_options(lie_chat_request *request,
                                     bool responses) {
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
                        "reasoning_effort",
                        "reasoning_budget"};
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
