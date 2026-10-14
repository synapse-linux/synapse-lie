/* SPDX-License-Identifier: MIT */
#include "event_delivery.h"
#include <stdlib.h>

lie_flow_status lie_http_loan_next(lie_http_event_loan *loan, lie_job *job,
                                   lie_record *record, bool recorded) {
  if (loan->borrowed)
    abort();
  lie_flow_status status = recorded ? lie_record_next(record, &loan->event)
                                    : lie_job_event_next(job, &loan->event);
  if (status == LIE_FLOW_OK && loan->event.kind != LIE_EVENT_TURN_END)
    loan->borrowed = true;
  return status;
}

void lie_http_loan_release(lie_http_event_loan *loan, lie_job *job,
                           bool grant_credit) {
  if (!loan->borrowed)
    return;
  if (lie_job_event_release(job, loan->event.ticket) != LIE_FLOW_OK)
    abort();
  if (grant_credit && loan->event.tokens)
    (void)lie_job_event_request(job, loan->event.tokens);
  loan->borrowed = false;
}

void lie_http_loan_cancel(lie_http_event_loan *loan, lie_job *job,
                          lie_choices *choices, bool background, bool writing,
                          bool grant_credit) {
  if (job && !background)
    lie_job_cancel(job);
  if (choices)
    lie_choices_cancel(choices);
  /* A pending libuv write still borrows the event. Its completion releases it. */
  if (!writing)
    lie_http_loan_release(loan, job, grant_credit);
}
