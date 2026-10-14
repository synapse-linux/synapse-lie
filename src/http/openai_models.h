/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_MODELS_H
#define LIE_HTTP_OPENAI_MODELS_H

#include <json-c/json.h>
#include <stdbool.h>
#include <stdint.h>

/* Protocol projection only: borrowed input, owned JSON result. */
json_object *lie_http_openai_model(const char *id, const char *owned_by,
                                   uint64_t context_tokens,
                                   uint32_t max_output_tokens, bool detail);

#endif
