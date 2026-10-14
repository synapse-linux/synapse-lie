/* SPDX-License-Identifier: MIT */
#include "stored_job_attach.h"
#include <stdint.h>

bool lie_http_stored_attach_job(const lie_http_stored_job_view *view) {
  lie_job *job = *view->job;
  lie_choices *choices = *view->choices;
  if (choices)
    lie_job_retain(job);
  size_t extra_charge = 0;
  for (unsigned i = 1;
       view->steering_enabled && choices && i < view->choice_count; ++i) {
    size_t bytes = lie_job_retention_bytes(lie_choices_job(choices, i));
    if (bytes > SIZE_MAX - extra_charge) {
      extra_charge = SIZE_MAX;
      break;
    }
    extra_charge += bytes;
  }
  if (!lie_record_charge(view->record, extra_charge) ||
      !lie_record_attach(view->record, job)) {
    if (choices)
      lie_job_release(job);
    lie_job_cancel(job);
    if (choices) {
      lie_choices_cancel(choices);
      lie_choices_release(choices);
      *view->choices = NULL;
    } else
      lie_job_release(job);
    *view->job = NULL;
    return false;
  }
  for (unsigned i = 1;
       view->steering_enabled && choices && i < view->choice_count; ++i) {
    view->steering_choices[i] = lie_choices_job(choices, i);
    lie_job_retain(view->steering_choices[i]);
  }
  return true;
}
