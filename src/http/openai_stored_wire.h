/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STORED_WIRE_H
#define LIE_HTTP_OPENAI_STORED_WIRE_H
#include "lie/chat.h"
#include "lie/records.h"
#include "lie/tools.h"
#include <json-c/json.h>
#include <stdbool.h>

/* Borrowed record and JSON values; the stored lifecycle retains ownership. */
typedef struct {
  lie_record *record;
  json_object *options, *completion;
  const char *model_id;
  bool responses, store, background;
} lie_stored_wire_view;

static inline bool lie_http_wire_is_output_text(json_object *part) {
  json_object *type = NULL;
  return json_object_object_get_ex(part, "type", &type) &&
         lie_json_literal(type, "output_text");
}

json_object *lie_http_project_stored(const lie_stored_wire_view *view);
json_object *lie_http_stored_options(lie_chat_request *request, bool responses);
#endif
