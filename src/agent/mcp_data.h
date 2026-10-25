/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_DATA_H
#define LIE_AGENT_MCP_DATA_H
#include "mcp.h"
bool la_mcp_data_text(json_object *, size_t limit, bool allow_empty);
bool la_mcp_data_uri(json_object *);
bool la_mcp_data_resource(json_object *);
bool la_mcp_data_content(json_object *);
bool la_mcp_data_descriptor(json_object *, const char *kind);
int la_mcp_prompt_arguments(json_object *descriptor, json_object *arguments, la_error *);
int la_mcp_selection_check(json_object *, la_error *);
/* Receipt-based freshness shared by discovery, catalog pages and reads.
 * Missing/negative TTL is stale; scope defaults private (0), public is 1. */
int la_mcp_data_cache_hint(json_object *, int64_t received, int64_t *expiry, int *scope, la_error *);
#endif
