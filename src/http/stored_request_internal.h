/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_REQUEST_INTERNAL_H
#define LIE_HTTP_STORED_REQUEST_INTERNAL_H

#include "lie/records.h"
#include "lie/worker.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stdint.h>
#include <uv.h>

struct server;
struct connection;

/* Mutable retained-request state belongs to the stored lifecycle and its
 * preparation path. The transport borrows this layout only for libuv handle
 * retirement and the synchronous wire view. */
struct stored_request {
  struct server *owner;
  struct stored_request *next;
  lie_record *record;
  uv_poll_t poll;
  bool polling, closing, background, responses, store;
  json_object *options;
  json_object *completion;
  uint64_t started;
  struct connection *foreground;
  unsigned choices;
  lie_job *steering_choices[LIE_CORE_JOBS]; /* Record owns choice 0. */
};

#endif
