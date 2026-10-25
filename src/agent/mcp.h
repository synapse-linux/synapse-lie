/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_H
#define LIE_AGENT_MCP_H
#include "process.h"
#define LA_MCP_FRAME_LIMIT (256u * 1024u)
#define LA_MCP_LOG_LIMIT (64u * 1024u)
typedef struct la_mcp la_mcp;
typedef enum { LA_MCP_AUTO, LA_MCP_2025, LA_MCP_2026 } la_mcp_profile;
typedef enum { LA_MCP_NOT_SENT, LA_MCP_SENT, LA_MCP_TERMINAL } la_mcp_phase;
typedef int (*la_mcp_notification)(void *, const char *method, json_object *params, la_error *);
typedef struct {
  la_mcp_profile profile;
  unsigned timeout_ms;
  int guard_fd; /* Borrowed writer lease, or -1 when no lease is supplied. */
  la_mcp_notification notification;
  void *notification_context;
} la_mcp_options;
typedef struct { int pid, exit_code; bool exited, term_sent, force_sent, transport_closed, remote, termination_expected; } la_mcp_retirement;
/* Explicit trusted argv, no shell or discovery. Failed open can retain a
 * process handle; close it before releasing the session writer. */
int la_mcp_stdio_open(la_mcp **, const char *const argv[], const char *workspace,
                       const la_mcp_options *, la_tick, void *, la_error *);
/* HTTPS (verified normally) or explicit loopback HTTP. Credentials are read
 * from a named environment variable; URLs cannot carry userinfo/fragments.
 * ca_file optionally selects a private trust bundle, never disables verification. */
int la_mcp_http_open(la_mcp **, const char *url, const char *bearer_environment,
                      const char *ca_file, const la_mcp_options *, la_tick, void *, la_error *);
/* The session owner receives private credentials over its nonce-checked IPC.
 * This form copies an optional bearer directly without changing process env. */
int la_mcp_http_open_token(la_mcp **, const char *url, const char *bearer,
                            const char *ca_file, const la_mcp_options *, la_tick, void *, la_error *);
/* Bind the admitted schema before HTTP tools/call. Header annotations are
 * validated and snapshotted; this does not register or authorize a tool. */
int la_mcp_tool_schema(la_mcp *, const char *name, json_object *schema, la_error *);
/* Raw component RPC, not a policy grant. Product callers must admit every tool
 * through the common registry/effect journal before crossing this frontier.
 * No automatic replay, restart, version change or approval continuation here. */
json_object *la_mcp_request(la_mcp *, const char *method, json_object *params,
                            unsigned timeout_ms, la_tick, void *, la_error *);
json_object *la_mcp_info(const la_mcp *);
/* Read-only refresh on an already selected modern peer. No fallback or era
 * change; result is independent from the opening diagnostics in mcp_info.
 * Product callers stage it with their catalogs before publishing admission. */
json_object *la_mcp_discover(la_mcp *, unsigned timeout_ms, int64_t *received_ms,
                              la_tick, void *, la_error *);
json_object *la_mcp_remote_error(const la_mcp *);
bool la_mcp_ready(const la_mcp *);
bool la_mcp_busy(const la_mcp *);
/* One bounded notification stream alongside the one ordinary RPC. Modern
 * filters require acknowledgement/correlation. Legacy HTTP uses its GET
 * stream; legacy resource subscriptions use ordinary control RPCs. */
int la_mcp_listen(la_mcp *, json_object *notifications, unsigned timeout_ms, la_tick, void *, la_error *);
int la_mcp_unlisten(la_mcp *, la_error *);
int la_mcp_poll(la_mcp *, unsigned wait_ms, la_error *); /* 0..50 ms, bounded work. */
json_object *la_mcp_listen_info(const la_mcp *);
const char *la_mcp_listen_state(const la_mcp *);
/* TERMINAL means a correlated response envelope was observed. input_required
 * and invalid result profiles do not establish a completed external effect. */
la_mcp_phase la_mcp_last_phase(const la_mcp *);
const char *la_mcp_diagnostics(const la_mcp *, size_t *, bool *truncated);
/* 0 retired normally or by our non-forced SIGTERM, -1 unexpected exit,
 * 1 still owns resources. The receipt always preserves the actual exit code.
 * A retained handle keeps the inherited writer lease until actual tree exit.
 * HTTP retirement proves local transport closure, never remote process exit. */
int la_mcp_close(la_mcp **, la_tick, void *, la_mcp_retirement *, la_error *);
#endif
