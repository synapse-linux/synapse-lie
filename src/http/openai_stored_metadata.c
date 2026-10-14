/* SPDX-License-Identifier: MIT */
#include "openai_stored_metadata.h"
#include "lie/tools.h"
#include <string.h>

json_object *lie_http_stored_metadata_parse(const char *body, size_t body_size) {
  bool valid = false;
  json_object *root = lie_json_parse(body, body_size, &valid);
  json_object *metadata = NULL;
  if (!valid || !json_object_is_type(root, json_type_object) ||
      json_object_object_length(root) != 1 ||
      !json_object_object_get_ex(root, "metadata", &metadata) ||
      !json_object_is_type(metadata, json_type_object) ||
      json_object_object_length(metadata) > 16) {
    json_object_put(root);
    return NULL;
  }
  json_object_object_foreach(metadata, key, value) {
    if (strlen(key) > 64 || !lie_json_text(value) ||
        json_object_get_string_len(value) > 512) {
      json_object_put(root);
      return NULL;
    }
  }
  json_object_get(metadata);
  json_object_put(root);
  return metadata;
}
