/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_CONNECTION_TRANSPORT_H
#define LIE_HTTP_CONNECTION_TRANSPORT_H
#include <stdbool.h>
#include <stdint.h>
typedef struct server server;
/* Bootstrap only. Transport owns parsing, sockets, writes and final close;
 * protocol modules use http_transport.h and never access a socket layout. */
void lie_http_transport_init(server *s);
/* The configured request budget applies independently to receipt and to the
 * complete request. Progress is observed, but never removes the total bound. */
void lie_http_transport_expire(server *s, uint64_t now_ns);
int lie_http_transport_listen(server *s, const char *host, int port,
                              bool management);
#endif
