/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_ADMISSION_H
#define LIE_HTTP_REQUEST_ADMISSION_H

#include "request_state.h"
#include "lie/worker.h"
#include <stdint.h>

typedef enum {
  LIE_HTTP_REQUEST_PREPARED,
  LIE_HTTP_REQUEST_ALLOCATION_FAILED,
  LIE_HTTP_REQUEST_BACKEND_UNAVAILABLE,
  LIE_HTTP_REQUEST_OUTPUT_LIMIT
} lie_http_request_prepare_status;

/* Runs once per parsed request. On success, input and policy are initialized.
 * The embedded state remains owned and retired by the connection lifecycle. */
lie_http_request_prepare_status lie_http_request_prepare(
    lie_http_request_state *state, const lie_chat_request *parsed,
    lie_worker *worker, const char *instance, uint64_t *request_counter,
    lie_core_request *input, lie_generation_policy *policy);

/* Publishes one job or a choices group to the shared core. The existing core
 * refusal code is returned unchanged for the HTTP bridge to project. */
int lie_http_request_submit(lie_http_request_state *state, lie_worker *worker,
                            const lie_core_request *input,
                            const lie_steering_schedule *steering);

#endif
