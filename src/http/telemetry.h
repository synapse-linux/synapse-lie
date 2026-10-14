/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TELEMETRY_H
#define LIE_HTTP_TELEMETRY_H

#include <json-c/json.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lie/worker.h"

typedef struct server server;

typedef enum {
    LIE_HTTP_REJECT_BACKEND,
    LIE_HTTP_REJECT_INVALID,
    LIE_HTTP_REJECT_CAPACITY
} lie_http_rejection;

bool lie_http_init_metrics(server *s);
void lie_http_telemetry_configure(server *s, bool timings, bool pipeline,
                                  bool loops, bool completions, bool diagnostics);
void lie_http_telemetry_response(server *s, size_t method, int code, uint64_t started_ns);
void lie_http_telemetry_reject(server *s, lie_http_rejection reason);
void lie_http_telemetry_tool_error(server *s);
void lie_http_telemetry_connections(server *s, size_t active);
void lie_http_telemetry_tick(server *s, uint64_t now_ns);
void lie_http_telemetry_worker_event(server *s, const lie_worker_info *info);
void lie_http_update_throughput(server *s, bool force);
json_object *lie_http_backend_json(server *s);
char *lie_http_llm_json(server *s);

#endif
