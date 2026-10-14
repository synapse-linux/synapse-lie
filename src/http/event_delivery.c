/* SPDX-License-Identifier: MIT */
#include "event_delivery.h"
#include "server_internal.h"
#include <stdlib.h>

lie_flow_status lie_http_event_next(connection *c, bool recorded) {
  if (c->loan)
    abort();
  lie_flow_status status = recorded ? lie_record_next(c->record, &c->event)
                                    : lie_job_event_next(c->job, &c->event);
  if (status == LIE_FLOW_OK && c->event.kind != LIE_EVENT_TURN_END)
    c->loan = true;
  return status;
}

void lie_http_event_release(connection *c) {
  if (!c->loan)
    return;
  if (lie_job_event_release(c->job, c->event.ticket) != LIE_FLOW_OK)
    abort();
  /* A background record keeps consuming after its foreground disconnects.
   * A cancelled foreground must not request more output credit. */
  if ((!c->closing || (c->stored && c->stored->background)) && c->event.tokens)
    (void)lie_job_event_request(c->job, c->event.tokens);
  c->loan = false;
}

void lie_http_event_cancel(connection *c) {
  if (c->job && (!c->stored || !c->stored->background))
    lie_job_cancel(c->job);
  if (c->choices)
    lie_choices_cancel(c->choices);
  /* A pending libuv write still borrows the event. Its completion releases it. */
  if (!c->writing)
    lie_http_event_release(c);
}

bool lie_http_event_has_loan(const connection *c) { return c->loan; }
