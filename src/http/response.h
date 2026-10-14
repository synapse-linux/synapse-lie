/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_RESPONSE_H
#define LIE_HTTP_RESPONSE_H
#include <stddef.h>

/* Pure response projection. The transport owns writes and connection state. */
const char *lie_http_status_reason(int code);
char *lie_http_response_format(int code, const char *type, const char *body,
                               size_t *bytes);
char *lie_http_error_body(int code, const char *key, const char *message,
                          const char *parameter);

#endif
