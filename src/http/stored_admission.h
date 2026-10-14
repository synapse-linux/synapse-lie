/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_ADMISSION_H
#define LIE_HTTP_STORED_ADMISSION_H

#include "lie/chat.h"
#include "lie/core.h"
#include <stdbool.h>

struct connection;

/* Prepare a retained record before core submission. On failure, neither the
 * connection nor the server list owns a record. The caller sends HTTP errors. */
bool lie_http_stored_prepare(struct connection *connection,
                             lie_chat_request *request, lie_core_request *input,
                             const lie_generation_policy *policy);
/* Attach the admitted job or retire both the job and prepared record. */
bool lie_http_stored_attach(struct connection *connection);
/* Retire a prepared record when core submission fails. */
void lie_http_stored_abort(struct connection *connection);

#endif
