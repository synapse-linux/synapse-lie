/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OUTPUT_POLICY_H
#define LIE_HTTP_OUTPUT_POLICY_H
#include "lie/worker.h"

/* Both OpenAI and Actuator report the core's admitted generation limit. */
static inline uint32_t lie_http_worker_output_policy_limit(lie_worker *worker) {
  lie_generation_policy policy;
  lie_generation_policy_init(&policy);
  if (worker)
    (void)lie_core_generation_policy_snapshot(worker, &policy, NULL);
  return policy.max_output_tokens;
}
#endif
