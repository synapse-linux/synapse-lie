/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_PROMPT_BUDGET_WIRE_H
#define LIE_HTTP_PROMPT_BUDGET_WIRE_H
#include "lie/prompt_budget.h"
#include <json-c/json.h>
json_object *lie_http_prompt_budget_json(const lie_prompt_budget_info *);
#endif
