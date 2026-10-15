/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <string.h>

static bool bounded_name(const char *name, size_t bytes) {
  return name[0] && memchr(name, 0, bytes);
}

static bool coherent_launcher_observation(const lie_kernel_plan_entry *entry) {
  return (entry->dispatch_count == 0) ==
         (entry->observed_route_mask == 0);
}

/* Admission owns the static selection. Retirement may publish only launcher
 * observations that still describe that exact admitted selection. */
lie_status lie_core_validate_kernel_plan(const lie_kernel_plan_info *plan,
                                         lie_error *error) {
  if (plan->abi_version != LIE_KERNEL_PLAN_ABI ||
      plan->struct_bytes != sizeof(*plan) ||
      plan->count > LIE_KERNEL_PLAN_MAX_ENTRIES ||
      (plan->supported &&
       (!plan->count || !plan->fingerprint ||
        !bounded_name(plan->provider, sizeof(plan->provider)))) ||
      (!plan->supported && (plan->count || plan->fingerprint))) {
    snprintf(error->message, sizeof(error->message),
             "invalid admitted kernel selection plan");
    return LIE_BACKEND_FAILED;
  }
  if (plan->supported)
    for (uint32_t i = 0; i < plan->count; ++i) {
      if (!bounded_name(plan->entries[i].name,
                        sizeof(plan->entries[i].name))) {
        snprintf(error->message, sizeof(error->message),
                 "invalid admitted kernel selection name");
        return LIE_BACKEND_FAILED;
      }
      /* A newly admitted model has not launched a request. Reject even a
       * coherent observation so stale provider counters cannot be attributed
       * to this core's requests. */
      if (plan->entries[i].dispatch_count ||
          plan->entries[i].observed_route_mask) {
        snprintf(error->message, sizeof(error->message),
                 "invalid admitted kernel launcher observation");
        return LIE_BACKEND_FAILED;
      }
    }
  return LIE_OK;
}

static bool same_kernel_selection(const lie_kernel_plan_entry *a,
                                  const lie_kernel_plan_entry *b) {
  return a->role == b->role && a->phase == b->phase &&
         a->storage_type == b->storage_type && a->k == b->k &&
         a->m == b->m && a->experts == b->experts &&
         a->selected_variant == b->selected_variant &&
         a->fallback_reason == b->fallback_reason &&
         a->requested == b->requested && a->compiled == b->compiled &&
         !strcmp(a->name, b->name) &&
         coherent_launcher_observation(b) &&
         b->dispatch_count >= a->dispatch_count &&
         (b->observed_route_mask & a->observed_route_mask) ==
             a->observed_route_mask;
}

lie_status lie_core_publish_kernel_dispatch(lie_core *w, lie_error *error) {
  if (!w->kernel_plan.supported || !w->model)
    return LIE_OK;
  lie_kernel_plan_info observed;
  lie_kernel_plan_info_init(&observed);
  if (lie_model_kernel_plan_snapshot(w->model, &observed, error) != LIE_OK) {
    if (!error->message[0])
      snprintf(error->message, sizeof(error->message),
               "kernel_plan_snapshot_failed");
    return LIE_BACKEND_FAILED;
  }
  bool invalid = observed.abi_version != LIE_KERNEL_PLAN_ABI ||
                 observed.struct_bytes != sizeof(observed) ||
                 !observed.supported ||
                 observed.count != w->kernel_plan.count ||
                 observed.fingerprint != w->kernel_plan.fingerprint ||
                 !bounded_name(observed.provider, sizeof(observed.provider)) ||
                 strcmp(observed.provider, w->kernel_plan.provider);
  if (!invalid)
    for (uint32_t i = 0; i < observed.count; ++i)
      if (!bounded_name(observed.entries[i].name,
                        sizeof(observed.entries[i].name)) ||
          !same_kernel_selection(&w->kernel_plan.entries[i],
                                 &observed.entries[i])) {
        invalid = true;
        break;
      }
  if (invalid) {
    snprintf(error->message, sizeof(error->message),
             "kernel_plan_changed_after_admission");
    return LIE_BACKEND_FAILED;
  }
  pthread_mutex_lock(&w->gate);
  for (uint32_t i = 0; i < observed.count; ++i) {
    w->kernel_plan.entries[i].dispatch_count =
        observed.entries[i].dispatch_count;
    w->kernel_plan.entries[i].observed_route_mask =
        observed.entries[i].observed_route_mask;
  }
  pthread_mutex_unlock(&w->gate);
  return LIE_OK;
}
