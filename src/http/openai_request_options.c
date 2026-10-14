/* SPDX-License-Identifier: MIT */
#include "openai_request_options.h"
#include <string.h>

json_object *lie_http_stored_options(const lie_chat_request *request,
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
                        "repeat_penalty",
                        "repeat_last_n",
                        "dry_multiplier",
                        "dry_base",
                        "dry_allowed_length",
                        "dry_penalty_last_n",
                        "dry_sequence_breakers",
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
