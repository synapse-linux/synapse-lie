/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_JOB_ATTACH_H
#define LIE_HTTP_STORED_JOB_ATTACH_H

#include "lie/choices.h"
#include "lie/records.h"
#include <stdbool.h>

/* The record and connection own these references. This borrowed view exists
 * only for the synchronous attach transaction; no transport state is used. */
typedef struct {
  lie_record *record;
  lie_job **job;
  lie_choices **choices;
  unsigned choice_count;
  bool steering_enabled;
  lie_job **steering_choices;
} lie_http_stored_job_view;

/* On failure, cancel and release the admitted job/choices, clear both owner
 * slots, and leave record rollback to the caller. On success, the record owns
 * choice zero and steering_choices owns each retained extra choice. */
bool lie_http_stored_attach_job(const lie_http_stored_job_view *view);

#endif
