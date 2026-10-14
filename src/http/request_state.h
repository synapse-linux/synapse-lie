/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_STATE_H
#define LIE_HTTP_REQUEST_STATE_H

#include "event_delivery.h"
#include "openai_replay.h"
#include "response.h"
#include "lie/choices.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct stored_request stored_request;

typedef struct {
  lie_http_output_state output;
  uint64_t logprob_cursor;
  json_object *completion;
  lie_job_info info;
  bool done;
} lie_http_choice_state;

/* Embedded in the transport connection: no second allocation or owner.
 * The request lifecycle retires these references after all libuv handles and
 * event loans have closed. Choice polls and TCP writes remain transport state. */
typedef struct {
  lie_http_event_loan delivery;
  lie_http_output_state output;
  lie_job *job;
  lie_record *record;
  stored_request *stored;
  json_object *stored_options; /* Borrowed while the stored record is attached. */
  bool stored_store, stored_background;
  lie_choices *choices;
  unsigned choice_count, choice_done, choice_cursor;
  lie_http_choice_state choice[LIE_CORE_JOBS];
  bool streaming, include_usage, logprobs, buffer_tool_turn, responses;
  bool response_reasoning_started, response_text_started;
  uint64_t logprob_cursor;
  json_object *wire_options;
  size_t tool_start_count;
  bool await_cancel, replay, debug_request_recorded;
  lie_http_replay_state replay_state;
  int64_t replay_after;
  uint64_t response_sequence;
  char request_id[96];
  int64_t created;
} lie_http_request_state;

#endif
