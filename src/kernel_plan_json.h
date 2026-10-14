/* SPDX-License-Identifier: MIT */
#ifndef LIE_KERNEL_PLAN_JSON_H
#define LIE_KERNEL_PLAN_JSON_H
#include "lie/kernel_plan.h"
#include <json-c/json.h>
/* One projection for the canonical bench and management HTTP client. */
json_object *lie_kernel_plan_json(const lie_kernel_plan_info *plan);
#endif
