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
#include "openai_wire.h"
#include "openai_replay.h"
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
typedef struct stored_request stored_request;
typedef struct {
  uv_poll_t poll;
  connection *parent;
  bool initialized, done, semantic_streamed;
  char *text, *reasoning;
  size_t bytes, capacity, reasoning_bytes, reasoning_capacity;
  uint64_t logprob_cursor;
  json_object *calls, *completion;
  lie_job_info info;
} choice_output;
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
  char *response, *body, *text, *reasoning;
  size_t body_capacity, text_bytes, text_capacity, reasoning_bytes,
      reasoning_capacity;
  bool response_reasoning_started;
  bool management, responded, input_done, closing, writing, streaming,
      include_usage;
  unsigned handles;
  enum { WRITE_FINAL, WRITE_STREAM, WRITE_STREAM_END } write_kind;
  uv_poll_t output_poll;
  bool poll_initialized;
  lie_http_event_loan delivery;
  lie_job *job;
  lie_record *record;
  stored_request *stored;
  lie_choices *choices;
  choice_output choice[LIE_CORE_JOBS];
  unsigned choice_count, choice_done, choice_cursor;
  bool logprobs;
  uint64_t logprob_cursor;
  json_object *wire_options;
  bool buffer_tool_turn, responses;
  bool semantic_streamed, response_text_started;
  size_t tool_start_count;
  bool await_cancel;
  bool replay;
  lie_http_replay_state replay_state;
  int64_t replay_after;
  uint64_t response_sequence;
  json_object *calls;
  char request_id[96];
  int64_t created;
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
};
struct stored_request {
  server *owner;
  stored_request *next;
  lie_record *record;
  uv_poll_t poll;
  bool polling, closing, background, responses, store;
  json_object *options;
  json_object *completion;
  uint64_t started;
  connection *foreground;
  unsigned choices;
  lie_job *steering_choices[LIE_CORE_JOBS]; /* Retained extra choices; record owns 0. */
};

/* The request holds job/record/choice references; delivery owns only the
 * borrowed event ticket. These inline adapters add no per-token dispatch. */
static inline lie_flow_status lie_http_event_next(connection *c,
                                                   bool recorded) {
  return lie_http_loan_next(&c->delivery, c->job, c->record, recorded);
}
static inline void lie_http_event_release(connection *c) {
  /* A background record continues after its foreground disconnects. */
  bool background = c->stored && c->stored->background;
  lie_http_loan_release(&c->delivery, c->job, !c->closing || background);
}
static inline void lie_http_event_cancel(connection *c) {
  bool background = c->stored && c->stored->background;
  lie_http_loan_cancel(&c->delivery, c->job, c->choices, background, c->writing,
                       !c->closing || background);
}
static inline bool lie_http_event_has_loan(const connection *c) {
  return c->delivery.borrowed;
}

void lie_http_respond(connection *c, int code, const char *type, const char *body);
/* Shared transport operations for source-owned HTTP output modules. The
 * connection and any pending libuv write remain owned by server.c. */
bool lie_http_output_append(char **p, size_t *capacity, size_t *used,
                            const char *text, size_t bytes);
void lie_http_close_connection(connection *c);
void lie_http_record_response(connection *c, int code);
void lie_http_queue_write(connection *c, char *owned, size_t bytes, int kind);
char *lie_http_wire_join(char *a, char *b);
/* Shared terminal policy; wire-specific SSE endings remain with each pump. */
bool lie_http_terminal_failure(connection *c, const lie_job_info *info);
void lie_http_error_detail(connection *c, int code, const char *key, const char *message);
void lie_http_error_response(connection *c, int code, const char *key);
uint32_t lie_http_output_policy_limit(server *s);
bool lie_http_backend_ready(server *s);
void lie_http_pump_replay(connection *c);
void lie_http_pump_job(connection *c);
void lie_http_submit_chat(connection *c);
#endif
