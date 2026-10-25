/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_REGISTRY_H
#define LIE_AGENT_REGISTRY_H
#include "extensions.h"
#include "mcp_registry.h"
#include "codemode.h"
/* Borrowed run-local view. Provider ownership stays with the session. */
typedef struct { la_extensions *extensions; la_mcp_registry *mcp; la_codemode *codemode; } la_registry;
bool la_registry_ready(const la_registry *);
unsigned la_registry_timeout(la_registry *, const char *);
json_object *la_registry_catalog(la_registry *, la_error *);
json_object *la_registry_root_catalog(la_registry *, la_error *);
int la_registry_validate(void *, const char *, json_object *, la_effect_class *, la_error *);
int la_registry_root_validate(void *, const char *, json_object *, la_effect_class *, la_error *);
json_object *la_registry_identity(la_registry *, const char *, la_error *);
json_object *la_registry_execute(la_registry *, const la_tool_context *, const char *, json_object *, la_error *);
#endif
