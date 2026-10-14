/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_LIFECYCLE_H
#define LIE_HTTP_REQUEST_LIFECYCLE_H

#include "lie/worker.h"
#include "lie/records.h"
#include "request_state.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct lie_http_stored_route_view lie_http_stored_route_view;
typedef struct lie_record lie_record;
typedef enum {
  LIE_HTTP_CANCEL_STARTED,
  LIE_HTTP_CANCEL_REFUSED,
  LIE_HTTP_CANCEL_MISSING
} lie_http_cancel_status;

/* Request-owned transitions; neither a connection nor a libuv handle is
 * borrowed. The transport pumps or writes only after these return. */
bool lie_http_request_terminal_failure(lie_http_request_state *request,
                                       const lie_job_info *info);
bool lie_http_request_begin_replay(lie_http_request_state *request,
                                   lie_records *records, const char *id,
                                   const lie_http_stored_route_view *stored,
                                   int64_t after);
lie_http_cancel_status lie_http_request_cancel_stored(
    lie_http_request_state *request, lie_records *records, const char *id,
    lie_record *record);

/* Called once after the last transport handle closes and no event is borrowed.
 * Releases request-owned references and output state; the transport retains
 * ownership of its parser, body buffer, libuv handles and connection memory. */
void lie_http_retire_request(lie_http_request_state *request,
                             bool server_stopping);

#endif
