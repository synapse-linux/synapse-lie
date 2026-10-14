/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_LIFECYCLE_H
#define LIE_HTTP_STORED_LIFECYCLE_H
#include <stdbool.h>
#include <stdint.h>
struct server;
struct stored_request;
/* The server owns each stored request; these operations run on its libuv loop.
 */
struct stored_request *lie_http_stored_find(struct server *s, const char *id,
                                            bool responses);
bool lie_http_stored_start(struct stored_request *r);
void lie_http_stored_dispose(struct stored_request *r);
/* Drop the foreground reference after its connection handles have closed. */
void lie_http_stored_detach(struct stored_request *r, bool stopping);
/* Run retained-record timeout and expiry on the server's libuv thread. */
void lie_http_stored_tick(struct server *s, uint64_t now_ns);
/* Retire records without a foreground connection during server shutdown. */
void lie_http_stored_shutdown(struct server *s);
#endif
