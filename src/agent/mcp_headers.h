/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_HEADERS_H
#define LIE_AGENT_MCP_HEADERS_H
#include "mcp.h"
#include <curl/curl.h>
typedef struct la_mcp_headers la_mcp_headers;
int la_mcp_headers_bind(la_mcp_headers **, const char *, json_object *, la_error *);
int la_mcp_headers_call(const la_mcp_headers *, const char *, json_object *, struct curl_slist **, la_error *);
int la_mcp_header_add(struct curl_slist **, const char *key, const char *value, bool encode, la_error *);
void la_mcp_headers_free(la_mcp_headers **);
void la_mcp_header_list_free(struct curl_slist *);
#endif
