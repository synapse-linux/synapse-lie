/* SPDX-License-Identifier: MIT */
#include "openai_models.h"

json_object *lie_http_openai_model(const char *id, const char *owned_by,
                                   uint64_t context_tokens,
                                   uint32_t max_output_tokens, bool detail) {
  json_object *model = json_object_new_object();
  json_object_object_add(model, "id", json_object_new_string(id));
  json_object_object_add(model, "object", json_object_new_string("model"));
  if (detail)
    json_object_object_add(model, "created", json_object_new_int64(0));
  json_object_object_add(model, "owned_by", json_object_new_string(owned_by));
  json_object_object_add(model, "context_length",
                         json_object_new_uint64(context_tokens));
  json_object_object_add(model, "max_output_tokens",
                         json_object_new_uint64(max_output_tokens));
  return model;
}
