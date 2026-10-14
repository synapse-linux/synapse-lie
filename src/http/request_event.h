/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_EVENT_H
#define LIE_HTTP_REQUEST_EVENT_H

#include "request_state.h"

/* One event-loan rule for the transport and both live OpenAI pumps. These
 * adapters stay inline on the token path and retain no additional reference. */
static inline lie_flow_status lie_http_request_event_next(
    lie_http_request_state *r, bool recorded) {
  return lie_http_loan_next(&r->delivery, r->job, r->record, recorded);
}

static inline void lie_http_request_event_release(lie_http_request_state *r,
                                                  bool closing) {
  bool background = r->stored && r->stored_background;
  lie_http_loan_release(&r->delivery, r->job, !closing || background);
}

static inline void lie_http_request_event_cancel(lie_http_request_state *r,
                                                 bool closing, bool writing) {
  bool background = r->stored && r->stored_background;
  lie_http_loan_cancel(&r->delivery, r->job, r->choices, background, writing,
                       !closing || background);
}

static inline bool lie_http_request_event_has_loan(
    const lie_http_request_state *r) {
  return r->delivery.borrowed;
}

typedef enum {
  LIE_HTTP_OUTPUT_WAIT,
  LIE_HTTP_OUTPUT_FLOW_ERROR,
  LIE_HTTP_OUTPUT_COPY_ERROR,
  LIE_HTTP_OUTPUT_EVENT
} lie_http_output_next_status;

/* Chat and multi-choice share the progress/loan/output transition. A copy
 * error leaves the loan borrowed so the caller can close, then release it in
 * the same order as the existing transport error path. */
static inline lie_http_output_next_status lie_http_request_next_output(
    lie_http_request_state *r, lie_http_output_state *output, bool recorded,
    bool retain_text, bool closing) {
  for (;;) {
    lie_flow_status status = lie_http_request_event_next(r, recorded);
    if (status == LIE_FLOW_WOULD_BLOCK || status == LIE_FLOW_CLOSED)
      return LIE_HTTP_OUTPUT_WAIT;
    if (status != LIE_FLOW_OK)
      return LIE_HTTP_OUTPUT_FLOW_ERROR;
    if (r->delivery.event.kind == LIE_EVENT_PROGRESS) {
      lie_http_request_event_release(r, closing);
      continue;
    }
    if (!lie_http_output_apply(output, &r->delivery.event, retain_text))
      return LIE_HTTP_OUTPUT_COPY_ERROR;
    return LIE_HTTP_OUTPUT_EVENT;
  }
}

#endif
