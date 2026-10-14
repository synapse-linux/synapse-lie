/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_EVENT_DELIVERY_H
#define LIE_HTTP_EVENT_DELIVERY_H

#include "lie/flow.h"
#include <stdbool.h>

typedef struct connection connection;

/* The transport borrows one event until its write completes or it closes. */
lie_flow_status lie_http_event_next(connection *c, bool recorded);
void lie_http_event_release(connection *c);
void lie_http_event_cancel(connection *c);
bool lie_http_event_has_loan(const connection *c);

#endif
