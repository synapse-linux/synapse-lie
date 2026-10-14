/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_ROUTE_API_H
#define LIE_HTTP_OPENAI_ROUTE_API_H

#include "json_text.h"
#include "url.h"
#include <stdbool.h>
#include <stdint.h>

struct connection;

/* Borrowed for one synchronous route call. The transport owns the storage. */
typedef struct {
  char *url;
  int method;
  const char *model_id;
} lie_openai_route_view;

typedef struct {
  const char *model_id;
  const char *backend_name;
  uint64_t context_tokens;
  uint32_t max_output_tokens;
} lie_openai_model_view;

lie_openai_route_view lie_http_openai_route_view(struct connection *c);
bool lie_http_openai_model_view(struct connection *c,
                                lie_openai_model_view *out);
void lie_http_openai_submit(struct connection *c, bool responses);
void lie_http_respond(struct connection *c, int code, const char *type,
                      const char *body);
void lie_http_error_response(struct connection *c, int code, const char *key);
void lie_http_error_detail(struct connection *c, int code, const char *key,
                           const char *message);
void lie_http_route_openai(struct connection *c, char *query);

#endif
