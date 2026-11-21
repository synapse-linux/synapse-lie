/* SPDX-License-Identifier: MIT */
#ifndef LIE_CHAT_H
#define LIE_CHAT_H
#include "lie/core.h"
#include "lie/text.h"
#include <stdbool.h>
#include <stddef.h>
#define LIE_CHAT_MAX_OUTPUT LIE_CORE_MAX_OUTPUT
#define LIE_CHAT_TOKEN_BYTES LIE_CORE_TOKEN_BYTES
struct json_object;
struct lie_chat_argument_owner;
/* Protocol-owned parsing storage. Structured strings borrow this JSON tree.
 * Admission copies normalized C data into the core before freeing this tree. */
typedef struct {
    lie_chat_message messages[LIE_CHAT_MAX_MESSAGES];
    lie_chat_details details[LIE_CHAT_MAX_MESSAGES];
    lie_chat_tool tools[LIE_CHAT_MAX_TOOLS];
    size_t count, tool_count;
    lie_image_input images[LIE_VISION_MAX_IMAGES];
    size_t image_count;
    unsigned max_tokens; /* Zero for an omitted/null HTTP limit. */
    lie_generation_options generation;
    uint32_t sampling_inherit;
    lie_reasoning_options reasoning;
    lie_logit_bias bias[LIE_LOGIT_BIAS_MAX];
    lie_output_format format;
    const char *schema_json;
    bool strict;
    bool truncate_oldest;
    bool reasoning_history_set;
    const char *stop[LIE_STOP_MAX];
    size_t stop_count;
    unsigned choices;
    bool store, background;
    const char *previous_response_id;
    bool stream, include_usage, parallel_tools;
    lie_tool_choice tool_choice;
    const char *named_tool;
    struct json_object *json_owner;
    struct lie_chat_argument_owner *argument_owner;
} lie_chat_request;
bool lie_chat_parse(const char *body, size_t bytes, const char *model_id,
                    lie_chat_request *, char error[256]);
/* Optional diagnostic for a rejected top-level field. Initializes *parameter
 * to NULL; on rejection returns a full owned name (no request values). Caller
 * frees it even when parsing fails. Existing parse entry point is unchanged. */
bool lie_chat_parse_detailed(const char *, size_t, const char *,
                             lie_chat_request *, char error[256], char **parameter);
void lie_chat_free(lie_chat_request *);
#endif
