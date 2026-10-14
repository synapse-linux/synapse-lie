/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_ACTUATOR_API_H
#define LIE_HTTP_ACTUATOR_API_H

/* Request-scope, borrowed view. The transport retains all handles and buffers. */
#include "lie/metrics.h"
#include "lie/worker.h"
#include <json-c/json.h>
#include <stddef.h>
#include <stdbool.h>

#define JSON_TYPE "application/vnd.spring-boot.actuator.v3+json"
#define PROM_TYPE "text/plain; version=0.0.4; charset=utf-8"

typedef struct server server;
typedef struct connection connection;
typedef struct {
  server *owner;
  char *url;
  int method;
  const char *body;
  size_t body_size;
  lie_worker *worker;
  lie_metrics *metrics;
  const char *instance;
} lie_actuator_view;

lie_actuator_view lie_http_actuator_view(connection *c);
char *lie_http_json_text(json_object *j);
void lie_http_respond(connection *c, int code, const char *type, const char *body);
void lie_http_error_detail(connection *c, int code, const char *key, const char *message);
void lie_http_error_response(connection *c, int code, const char *key);
bool lie_http_decode_component(char *value);
bool lie_http_backend_ready(server *s);
json_object *lie_http_backend_json(server *s);
void lie_http_update_throughput(server *s, bool force);
char *lie_http_llm_json(server *s);
void lie_http_route_actuator(connection *c, char *query);

#endif
