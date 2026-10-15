/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_ADMISSION_H
#define LIE_HTTP_OPENAI_ADMISSION_H
#include "http_transport.h"
#include "request_state.h"
#include "lie/worker.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
struct connection;
struct server;

/* Borrowed for one synchronous admission on the owning libuv thread.
 * Transport builds this view; the bridge never inspects its private layout. */
typedef struct {
  struct server *owner;
  lie_http_request_state *request;
  const char *body;
  size_t body_size;
  const char *model_id;
  const char *instance;
  lie_worker *worker;
  uint64_t *request_counter;
  lie_cache_metadata cache_context; /* Connection-owned fixed provenance snapshot. */
  bool headers_valid;
} lie_http_admission_view;

lie_http_admission_view lie_http_openai_admission_borrow(struct connection *c);
/* Returns false after sending an admission error; true owns an admitted job. */
bool lie_http_admit_chat(struct connection *c);
#endif
