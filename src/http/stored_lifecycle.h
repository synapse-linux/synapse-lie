/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_LIFECYCLE_H
#define LIE_HTTP_STORED_LIFECYCLE_H
#include <stdbool.h>
struct server;
struct stored_request;
/* The server owns each stored request; these operations run on its libuv loop.
 */
struct stored_request *lie_http_stored_find(struct server *s, const char *id,
                                            bool responses);
bool lie_http_stored_start(struct stored_request *r);
void lie_http_stored_dispose(struct stored_request *r);
#endif
