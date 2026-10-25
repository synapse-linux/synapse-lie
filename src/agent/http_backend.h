/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_HTTP_BACKEND_H
#define LIE_AGENT_HTTP_BACKEND_H
#include "agent.h"
#include "lie/agent/backend.h"

/* endpoint is the complete Chat Completions URL. Credentials are copied into
 * transport-owned headers and never included in events or the journal. */
int la_http_backend(lie_agent_backend_ops *, const char *endpoint,
                    const char *api_key, la_error *);
/* A selected numeric discovery endpoint bypasses proxies and connection reuse. */
int la_http_backend_selected(lie_agent_backend_ops *, const char *endpoint,
                              const char *api_key, la_error *);
#endif
