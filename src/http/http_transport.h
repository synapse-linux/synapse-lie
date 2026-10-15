/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TRANSPORT_H
#define LIE_HTTP_TRANSPORT_H

#include <stdbool.h>
#include <stddef.h>

typedef struct connection connection;

/* The transport owns the connection, pending write and HTTP response. */
enum { WRITE_FINAL, WRITE_STREAM, WRITE_STREAM_END };
void lie_http_respond(connection *c, int code, const char *type, const char *body);
void lie_http_close_connection(connection *c);
void lie_http_record_response(connection *c, int code);
void lie_http_queue_write(connection *c, char *owned, size_t bytes, int kind);
void lie_http_begin_stream(connection *c, char *first, int kind, bool nosniff);
char *lie_http_wire_join(char *a, char *b);
/* Default status reason when message is NULL. */
void lie_http_error_parameter(connection *c, int code, const char *key,
                              const char *message, const char *parameter);
void lie_http_error_detail(connection *c, int code, const char *key,
                           const char *message);
void lie_http_error_response(connection *c, int code, const char *key);

#endif
