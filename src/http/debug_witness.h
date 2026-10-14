/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_DEBUG_WITNESS_H
#define LIE_HTTP_DEBUG_WITNESS_H

typedef struct connection connection;

void lie_http_debug_request_begin(connection *);
void lie_http_debug_request_end(connection *);

#endif
