/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STORED_METADATA_H
#define LIE_HTTP_OPENAI_STORED_METADATA_H
#include <json-c/json.h>
#include <stddef.h>

/* Returns an owned metadata reference, or NULL when the wire body is invalid. */
json_object *lie_http_stored_metadata_parse(const char *body, size_t body_size);
#endif
