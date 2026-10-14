/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STORED_H
#define LIE_HTTP_OPENAI_STORED_H
#include <stdbool.h>
#include <stddef.h>
struct connection;
struct server;
/* Borrowed for one synchronous route call; transport keeps all ownership. */
typedef struct {
  struct server *owner;
  const char *url;
  const char *body;
  size_t body_size, request_id_capacity;
  int method;
  bool steering_enabled;
} lie_http_stored_connection_view;
lie_http_stored_connection_view lie_http_stored_connection_borrow(struct connection *c);
/* Returns true when a stored-object route handled the request. */
bool lie_http_route_openai_stored(struct connection *c, char *query);
#endif
