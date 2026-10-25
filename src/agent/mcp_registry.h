/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_MCP_REGISTRY_H
#define LIE_AGENT_MCP_REGISTRY_H
#include "mcp.h"
#include "tools.h"
typedef struct la_mcp_registry la_mcp_registry;
/* Credentials contain named environment references resolved by the launcher,
 * never persisted or added to the process environment. NULL uses getenv. */
int la_mcp_registry_open(la_mcp_registry **, const char *profile, const char *workspace,
                           int guard_fd, json_object *credentials, la_tick, void *, la_error *);
bool la_mcp_registry_ready(const la_mcp_registry *);
/* Alive excludes catalog invalidation: an atomic refresh can retain these
 * connections. Only call refresh at an owner quiescence/admission boundary. */
bool la_mcp_registry_alive(const la_mcp_registry *);
int la_mcp_registry_poll(la_mcp_registry *, la_error *);
int la_mcp_registry_refresh(la_mcp_registry *, bool access, la_tick, void *, la_error *);
bool la_mcp_registry_has(la_mcp_registry *, const char *name);
const char *la_mcp_registry_generation(const la_mcp_registry *);
unsigned la_mcp_registry_timeout(la_mcp_registry *, const char *);
json_object *la_mcp_registry_catalog(la_mcp_registry *, la_error *);
json_object *la_mcp_registry_report(la_mcp_registry *, la_error *);
json_object *la_mcp_registry_status(const la_mcp_registry *); /* Bounded private IPC view; no URI/filter/descriptors. */
/* Application-controlled data catalogs/selections; these do not expose prompt
 * execution or resource reads as model/SDK tools or grant execution authority. */
json_object *la_mcp_registry_data_catalog(la_mcp_registry *, la_error *);
int la_mcp_registry_context_validate(la_mcp_registry *, json_object *selection, la_error *);
json_object *la_mcp_registry_context(la_mcp_registry *, json_object *selection,
                                     la_tick, void *, la_error *);
int la_mcp_registry_validate(la_mcp_registry *, const char *, json_object *, la_effect_class *, la_error *);
json_object *la_mcp_registry_identity(la_mcp_registry *, const char *, la_error *);
json_object *la_mcp_registry_execute(la_mcp_registry *, const la_tool_context *, const char *, json_object *, la_error *);
int la_mcp_registry_close(la_mcp_registry **, la_store *, la_tick, void *, la_error *);
/* Bounded explicit profile validation and private credential transfer helpers. */
json_object *la_mcp_profile_credentials(const char *profile, la_error *);
bool la_mcp_credentials_valid(json_object *);
void la_mcp_credentials_free(json_object **);
#endif
