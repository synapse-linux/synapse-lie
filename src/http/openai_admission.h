/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_ADMISSION_H
#define LIE_HTTP_OPENAI_ADMISSION_H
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
} lie_http_admission_view;

lie_http_admission_view lie_http_openai_admission_borrow(struct connection *c);
/* Returns false after sending an admission error; true owns an admitted job. */
bool lie_http_admit_chat(struct connection *c);
/* Transport-owned OpenAI error projection, with default reason when message is
 * NULL. */
void lie_http_error_parameter(struct connection *c, int code, const char *key,
                              const char *message, const char *parameter);
void lie_http_error_response(struct connection *c, int code, const char *key);
#endif
