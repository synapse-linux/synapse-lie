/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STORED_H
#define LIE_HTTP_OPENAI_STORED_H
#include <stdbool.h>
struct connection;
/* Returns true when a stored-object route handled the request. */
bool lie_http_route_openai_stored(struct connection *c, char *query);
#endif
