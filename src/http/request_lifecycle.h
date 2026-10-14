/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_LIFECYCLE_H
#define LIE_HTTP_REQUEST_LIFECYCLE_H

#include "lie/worker.h"
#include "request_state.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct connection connection;
typedef struct server server;
typedef struct lie_http_stored_route_view lie_http_stored_route_view;
typedef struct lie_record lie_record;
typedef enum {
  LIE_HTTP_CANCEL_STARTED,
  LIE_HTTP_CANCEL_REFUSED,
  LIE_HTTP_CANCEL_MISSING
} lie_http_cancel_status;

/* Request admission, terminal policy and event pumping run on the server's
 * libuv thread. The transport retains all connection and write handles. */
bool lie_http_terminal_failure(connection *c, const lie_job_info *info);
uint32_t lie_http_output_policy_limit(server *s);
bool lie_http_backend_ready(server *s);
/* Acquire the observer's own record reference before enabling replay or
 * cancellation polling. The caller maps an unavailable record to HTTP. */
bool lie_http_begin_stored_replay(connection *c, const char *id,
                                  const lie_http_stored_route_view *stored,
                                  int64_t after);
lie_http_cancel_status lie_http_cancel_stored(connection *c, const char *id,
                                              lie_record *record);
void lie_http_pump_replay(connection *c);
void lie_http_pump_job(connection *c);
void lie_http_submit_chat(connection *c);
/* Called once after the last transport handle closes and no event is borrowed.
 * Releases request-owned references and output state; the transport retains
 * ownership of its parser, body buffer, libuv handles and connection memory. */
void lie_http_retire_request(lie_http_request_state *request,
                             bool server_stopping);

#endif
