/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_INTERNAL_H
#define LIE_AGENT_MCP_INTERNAL_H
#include "mcp.h"
#include "mcp_subscription.h"
typedef struct la_mcp_transport la_mcp_transport;
struct la_mcp_transport {
  void *context;
  int (*exchange)(la_mcp_transport *, json_object *, unsigned, la_tick, void *, json_object **, la_error *);
  int (*close)(la_mcp_transport *, la_tick, void *, la_mcp_retirement *, la_error *);
  const char *(*diagnostics)(const la_mcp_transport *, size_t *, bool *);
  int (*tool_schema)(la_mcp_transport *, const char *, json_object *, la_error *);
  int (*listen_start)(la_mcp_transport *, json_object *, unsigned, la_error *);
  int (*listen_stop)(la_mcp_transport *, la_error *);
  int (*poll)(la_mcp_transport *, unsigned, la_error *);
  la_mcp_subscription subscription;
  la_mcp_phase phase;
  bool modern, probing, timed_out, cancelled, poisoned, busy, legacy_probe;
  la_mcp_notification notification;
  void *notification_context;
};
struct la_mcp {
  la_mcp_transport io;
  uint64_t next_id;
  unsigned timeout;
  la_mcp_profile profile;
  bool ready;
  int64_t info_received_ms;
  json_object *info, *remote_error;
};
json_object *la_mcp_field(json_object *, const char *);
int la_mcp_negotiate(la_mcp *, la_mcp_profile, la_tick, void *, la_error *);
#endif
