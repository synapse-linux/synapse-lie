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

#endif
