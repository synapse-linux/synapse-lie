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
#include <json-c/json.h>
#include <llhttp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <uv.h>
#define JSON_TYPE "application/vnd.spring-boot.actuator.v3+json"
#define PROM_TYPE "text/plain; version=0.0.4; charset=utf-8"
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
  bool poll_initialized, loan;
  lie_event event;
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
  bool replay, replay_started;
  size_t replay_index;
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
  lie_meter uptime, ready, connections_meter, rejected, tokens, http[3][3];
  uint64_t started;
  char instance[64];
  const char *model_id;
  lie_worker *worker;
  lie_records *records;
  stored_request *stored;
  uv_poll_t worker_poll;
  bool worker_poll_initialized;
  uint64_t request_counter, generated_seen, reasoning_seen,
      inference_timeout_ns;
  unsigned max_active;
  bool steering_enabled;
  lie_meter rejected_capacity, rejected_invalid, tool_errors, reasoning_tokens;
  lie_meter reasoning_diagnostics[4];
  uint64_t reasoning_diagnostics_seen[4];
  lie_meter phase_tokens[2], phase_duration[2], phase_mean[2], phase_chunk[2];
  lie_throughput_info throughput_seen;
  uint64_t debug_calls[2], debug_last_ns, settled_seen;
  bool debug_timings;
  bool debug_pipeline;
  bool diagnostics_enabled;
  uint64_t pipeline_last_ns, pipeline_calls;
  lie_meter diagnostic_time[8], diagnostic_bucket[4][3];
  lie_meter diagnostic_enabled, diagnostic_valid;
  lie_diagnostics_info diagnostics_seen;
  bool debug_loops;
  lie_loop_info loops_seen;
  lie_meter loop_counters[6],loop_last[3];
  bool debug_completions;
  lie_completion_info completions_seen;
  lie_meter completion_counters[5],diagnostic_shape[2][3];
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

char *lie_http_json_text(json_object *j);
void lie_http_respond(connection *c, int code, const char *type, const char *body);
void lie_http_error_detail(connection *c, int code, const char *key, const char *message);
void lie_http_error_response(connection *c, int code, const char *key);
json_object *lie_http_stored_object(stored_request *r);
stored_request *lie_http_stored_find(server *s, const char *id, bool responses);
void lie_http_stored_steering(connection *c, stored_request *r, const char *id,
                              unsigned choice, bool explicit_choice);
uint32_t lie_http_output_policy_limit(server *s);
bool lie_http_backend_ready(server *s);
void lie_http_pump_replay(connection *c);
void lie_http_pump_job(connection *c);
void lie_http_submit_chat(connection *c);
json_object *lie_http_backend_json(server *s);
void lie_http_update_throughput(server *s, bool force);
char *lie_http_llm_json(server *s);
bool lie_http_decode_component(char *value);
void lie_http_route_openai(connection *c, char *query);
void lie_http_route_actuator(connection *c, char *query);
#endif
