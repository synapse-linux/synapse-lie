/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXPERT_STREAM_JSON_H
#define LIE_EXPERT_STREAM_JSON_H
#include "lie/core.h"
#include <json-c/json.h>
/* Frontend-only projection shared by management HTTP and core bench. Core and
 * cache acquire no JSON/protocol dependency; this never drives their progress. */
json_object *lie_expert_stream_json(const lie_core_expert_stream_info *);
#endif
