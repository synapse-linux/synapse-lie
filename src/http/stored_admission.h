/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_ADMISSION_H
#define LIE_HTTP_STORED_ADMISSION_H

#include "lie/chat.h"
#include "lie/core.h"
#include "lie/records.h"
#include "lie/worker.h"
#include "request_state.h"
#include <stdbool.h>

struct connection;
struct server;
struct stored_request;

/* Borrowed for one admission transaction on the server's libuv thread.
 * The server owns the retained list; the connection owns request state. */
typedef struct {
  struct server *owner;
  struct connection *foreground;
  struct stored_request **stored_head;
  lie_http_request_state *request;
  lie_records *records;
  lie_worker *worker;
  bool steering_enabled;
} lie_http_stored_admission_view;

lie_http_stored_admission_view lie_http_stored_admission_borrow(
    struct connection *connection);

/* Prepare a retained record before core submission. On failure, neither the
 * connection nor the server list owns a record. The caller sends HTTP errors. */
bool lie_http_stored_prepare(const lie_http_stored_admission_view *view,
                             lie_chat_request *request, lie_core_request *input,
                             const lie_generation_policy *policy);
/* Attach the admitted job or retire both the job and prepared record. */
bool lie_http_stored_attach(const lie_http_stored_admission_view *view);
/* Retire a prepared record when core submission fails. */
void lie_http_stored_abort(const lie_http_stored_admission_view *view);

#endif
