/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TELEMETRY_H
#define LIE_HTTP_TELEMETRY_H

#include <json-c/json.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lie/metrics.h"
#include "lie/worker.h"

typedef struct server server;
typedef struct lie_http_telemetry_state lie_http_telemetry_state;
/* Borrowed for one synchronous reactor call; no allocation or ownership
 * transfer. The telemetry module sees only these inputs, not libuv handles. */
typedef struct {
    lie_metrics *metrics;
    lie_http_telemetry_state *telemetry;
    lie_worker *worker;
    const char *model_id;
    uint64_t started;
    unsigned max_active;
    bool stopping;
} lie_http_telemetry_view;

typedef enum {
    LIE_HTTP_REJECT_BACKEND,
    LIE_HTTP_REJECT_INVALID,
    LIE_HTTP_REJECT_CAPACITY
} lie_http_rejection;

/* Transport-facing functions take an opaque server. The implementation in
 * telemetry_bridge.c borrows the narrow view for each synchronous call. Only
 * server.c reads the full server layout to construct that view. */
lie_http_telemetry_view lie_http_server_telemetry_view(server *s);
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

bool lie_http_init_metrics_view(lie_http_telemetry_view *s);
void lie_http_telemetry_configure_view(lie_http_telemetry_view *s, bool timings, bool pipeline,
                                  bool loops, bool completions, bool diagnostics);
void lie_http_telemetry_response_view(lie_http_telemetry_view *s, size_t method, int code, uint64_t started_ns);
void lie_http_telemetry_reject_view(lie_http_telemetry_view *s, lie_http_rejection reason);
void lie_http_telemetry_tool_error_view(lie_http_telemetry_view *s);
void lie_http_telemetry_connections_view(lie_http_telemetry_view *s, size_t active);
void lie_http_telemetry_tick_view(lie_http_telemetry_view *s, uint64_t now_ns);
void lie_http_telemetry_worker_event_view(lie_http_telemetry_view *s, const lie_worker_info *info);
void lie_http_update_throughput_view(lie_http_telemetry_view *s, bool force);
json_object *lie_http_backend_json_view(lie_http_telemetry_view *s);
char *lie_http_llm_json_view(lie_http_telemetry_view *s);

#endif
