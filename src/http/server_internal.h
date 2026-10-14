/* SPDX-License-Identifier: MIT */
#ifndef LIE_SERVER_HTTP_INTERNAL_H
#define LIE_SERVER_HTTP_INTERNAL_H
/* Private server contract. The transport owns every connection and libuv handle. */
#include "lie/choices.h"
#include "lie/metrics.h"
#include "lie/records.h"
#include "lie/responses.h"
#include "lie/state.h"
#include "lie/tools.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include "json_text.h"
#include "event_delivery.h"
#include "http_transport.h"
#include "openai_wire.h"
#include "openai_replay.h"
#include "request_event.h"
#include "request_transport.h"
#include "response.h"
#include "telemetry_state.h"
#include "telemetry.h"
#include <json-c/json.h>
#include <llhttp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <uv.h>
typedef struct server server;
typedef struct connection connection;
typedef struct {
  uv_poll_t poll;
  connection *parent;
  bool initialized;
} choice_poll;
typedef struct {
  uv_tcp_t tcp;
  server *owner;
  bool management;
} listener;
struct connection {
  uv_tcp_t tcp;
  uv_write_t write;
  llhttp_t parser;
  server *owner;
  connection *next;
  char url[2048];
  size_t url_size, headers_size, body_size, wire_size;
  uint64_t started;
  char *response, *body;
  size_t body_capacity;
  bool management, responded, input_done, closing, writing;
  unsigned handles;
  int write_kind;
  uv_poll_t output_poll;
  bool poll_initialized;
  lie_http_request_state request;
  choice_poll choice_poll[LIE_CORE_JOBS];
};
struct server {
  uv_loop_t loop;
  listener api, management;
  uv_timer_t timer;
  uv_signal_t interrupt, terminate;
  llhttp_settings_t settings;
  connection *connections;
  size_t active;
  bool stopping;
  lie_metrics *metrics;
  lie_http_telemetry_state telemetry;
  uint64_t started;
  char instance[64];
  const char *model_id;
  lie_worker *worker;
  lie_records *records;
  stored_request *stored;
  uv_poll_t worker_poll;
  bool worker_poll_initialized;
  uint64_t request_counter, inference_timeout_ns;
  unsigned max_active;
  bool steering_enabled;
  int debug_request_fd; /* Explicit private artifact directory; -1 disables. */
};
/* The request holds job/record/choice references; delivery owns only the
 * borrowed event ticket. These inline adapters add no per-token dispatch. */
static inline void lie_http_event_release(connection *c) {
  lie_http_request_event_release(&c->request, c->closing);
}
static inline void lie_http_event_cancel(connection *c) {
  lie_http_request_event_cancel(&c->request, c->closing, c->writing);
}
static inline bool lie_http_event_has_loan(const connection *c) {
  return lie_http_request_event_has_loan(&c->request);
}
#endif
