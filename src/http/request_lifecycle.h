/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_LIFECYCLE_H
#define LIE_HTTP_REQUEST_LIFECYCLE_H

#include "lie/worker.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct connection connection;
typedef struct server server;

/* Request admission, terminal policy and event pumping run on the server's
 * libuv thread. The transport retains all connection and write handles. */
bool lie_http_terminal_failure(connection *c, const lie_job_info *info);
uint32_t lie_http_output_policy_limit(server *s);
bool lie_http_backend_ready(server *s);
void lie_http_pump_replay(connection *c);
void lie_http_pump_job(connection *c);
void lie_http_submit_chat(connection *c);

#endif
