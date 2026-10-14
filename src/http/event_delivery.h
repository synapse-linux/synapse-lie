/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_EVENT_DELIVERY_H
#define LIE_HTTP_EVENT_DELIVERY_H

#include "lie/choices.h"
#include "lie/records.h"
#include <stdbool.h>

typedef struct {
  lie_event event;
  bool borrowed;
} lie_http_event_loan;

/* The transport borrows one event until its write completes or it closes.
 * Job and record ownership remain with the request, not this loan. */
lie_flow_status lie_http_loan_next(lie_http_event_loan *loan, lie_job *job,
                                   lie_record *record, bool recorded);
void lie_http_loan_release(lie_http_event_loan *loan, lie_job *job,
                           bool grant_credit);
void lie_http_loan_cancel(lie_http_event_loan *loan, lie_job *job,
                          lie_choices *choices, bool background, bool writing,
                          bool grant_credit);

#endif
