/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_JSON_TEXT_H
#define LIE_HTTP_JSON_TEXT_H
#include <json-c/json.h>
/* Consumes the JSON object and returns an owned serialized string. */
char *lie_http_json_text(json_object *value);
#endif
