/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_CONTEXT_H
#define LIE_AGENT_MCP_CONTEXT_H
#include "mcp_registry.h"
json_object *la_mcp_context_read(const char *absolute_path, la_error *);
/* Explicit application/user selection. Commits one labelled data message and
 * provenance receipt atomically, only after the entire bounded batch succeeds.
 * It does not execute a model or turn remote prompt roles into actual roles. */
int la_mcp_context_import(la_store *, la_mcp_registry *, json_object *selection,
                           la_tick, void *, bool jsonl, la_error *);
#endif
