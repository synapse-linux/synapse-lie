/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_SUBSCRIPTION_H
#define LIE_AGENT_MCP_SUBSCRIPTION_H
#include "mcp.h"
typedef enum { LA_MCP_WATCH_OFF, LA_MCP_WATCH_STARTING, LA_MCP_WATCH_ACTIVE,
               LA_MCP_WATCH_ENDED, LA_MCP_WATCH_UNSUPPORTED, LA_MCP_WATCH_FAILED } la_mcp_watch_state;
typedef struct {
  uint64_t id, retired;
  la_mcp_watch_state state;
  json_object *requested, *accepted;
  int64_t error_code;
} la_mcp_subscription;
typedef struct la_mcp_transport la_mcp_transport;
int la_mcp_subscription_filter(json_object *, la_error *);
/* 1 handled, 0 belongs to the ordinary RPC, -1 invalid subscription traffic. */
int la_mcp_subscription_packet(la_mcp_transport *, json_object *, la_error *);
void la_mcp_subscription_clear(la_mcp_subscription *);
#endif
