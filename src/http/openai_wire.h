/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_WIRE_H
#define LIE_HTTP_OPENAI_WIRE_H
#include "openai_stored_wire.h"
#include "lie/worker.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LIE_HTTP_MAX_RESPONSE (32u * 1024u * 1024u)

typedef struct connection connection;
typedef struct stored_request stored_request;

/* Borrowed for one synchronous wire projection. The transport owns the
 * options, job, strings and mutable stream cursor for the entire call. */
typedef struct {
  const char *request_id, *reasoning;
  size_t reasoning_bytes, event_token_end;
  json_object *options;
  lie_job *job;
  uint64_t *logprob_cursor;
  bool responses, replay, logprobs, stored, store, background;
  bool multiple_choices;
} lie_live_wire_view;

/* OpenAI projections borrow request state; the caller retains connection,
 * record and libuv ownership. Returned JSON/options belong to the caller. */
json_object *lie_http_record_calls(lie_record_view *view);
/* One terminal Chat message for both single- and multiple-choice routes.
 * Borrows strings and calls; the caller owns the returned JSON object. */
json_object *lie_http_assistant_message(const char *text, size_t text_bytes,
                                        const char *reasoning,
                                        size_t reasoning_bytes,
                                        json_object *calls);
/* Consumes owned and returns a new owned wire string or NULL. */
lie_live_wire_view lie_http_borrow_wire_view(connection *connection);
char *lie_http_decorate_wire(connection *connection, char *owned, bool stream);
char *lie_http_decorate_wire_view(lie_live_wire_view *view, char *owned,
                                  bool stream);
#endif
