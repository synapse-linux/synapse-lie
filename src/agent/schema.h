/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_SCHEMA_H
#define LIE_AGENT_SCHEMA_H
#include "agent.h"
#define LA_SCHEMA_PROFILE "lie-json-schema-2020-12-subset-1"
/* Bounded, explicit JSON Schema vocabulary. Unknown keywords and references
 * are refused, never dropped or inferred from TypeScript declarations. */
int la_schema_check(json_object *, la_error *);
int la_schema_match(json_object *schema, json_object *instance, la_error *);
#endif
