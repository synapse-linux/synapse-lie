/* SPDX-License-Identifier: MIT */
#include "telemetry.h"
#include "server_internal.h"

lie_http_telemetry_view lie_http_server_telemetry_view(server *s) {
  return (lie_http_telemetry_view){.metrics=s->metrics, .telemetry=&s->telemetry,
                                   .worker=s->worker, .model_id=s->model_id,
                                   .started=s->started, .max_active=s->max_active,
                                   .stopping=s->stopping};
}

bool lie_http_init_metrics(server *s) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  return lie_http_init_metrics_view(&v);
}
void lie_http_telemetry_configure(server *s, bool timings, bool pipeline,
                                  bool loops, bool completions, bool diagnostics) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_configure_view(&v,timings,pipeline,loops,completions,diagnostics);
}
void lie_http_telemetry_response(server *s, size_t method, int code, uint64_t started_ns) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_response_view(&v,method,code,started_ns);
}
void lie_http_telemetry_reject(server *s, lie_http_rejection reason) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_reject_view(&v,reason);
}
void lie_http_telemetry_tool_error(server *s) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_tool_error_view(&v);
}
void lie_http_telemetry_connections(server *s, size_t active) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_connections_view(&v,active);
}
void lie_http_telemetry_tick(server *s, uint64_t now_ns) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_tick_view(&v,now_ns);
}
void lie_http_telemetry_worker_event(server *s, const lie_worker_info *info) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_telemetry_worker_event_view(&v,info);
}
void lie_http_update_throughput(server *s, bool force) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  lie_http_update_throughput_view(&v,force);
}
json_object *lie_http_backend_json(server *s) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  return lie_http_backend_json_view(&v);
}
char *lie_http_llm_json(server *s) {
  lie_http_telemetry_view v=lie_http_server_telemetry_view(s);
  return lie_http_llm_json_view(&v);
}
