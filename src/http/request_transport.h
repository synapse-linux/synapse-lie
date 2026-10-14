/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_TRANSPORT_H
#define LIE_HTTP_REQUEST_TRANSPORT_H

#include "request_lifecycle.h"

typedef struct connection connection;
typedef struct server server;

/* Connection/libuv adapters to the request-owned transitions. They run on the
 * server loop; the transport owns polling, writes and connection closure. */
bool lie_http_terminal_failure(connection *c, const lie_job_info *info);
uint32_t lie_http_output_policy_limit(server *s);
bool lie_http_backend_ready(server *s);
bool lie_http_begin_stored_replay(connection *c, const char *id,
                                  const lie_http_stored_route_view *stored,
                                  int64_t after);
lie_http_cancel_status lie_http_cancel_stored(connection *c, const char *id,
                                              lie_record *record);
void lie_http_pump_replay(connection *c);
void lie_http_pump_job(connection *c);
void lie_http_submit_chat(connection *c);

#endif
