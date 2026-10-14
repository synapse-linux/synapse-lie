/* SPDX-License-Identifier: MIT */
#include "core_clock.h"
#include <time.h>

bool lie_core_monotonic_ns(uint64_t *out) {
  if (!out)
    return false;
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
      t.tv_nsec >= 1000000000 ||
      (uint64_t)t.tv_sec >
          (UINT64_MAX - (uint64_t)t.tv_nsec) / UINT64_C(1000000000))
    return false;
  *out = (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
  return true;
}

bool lie_core_queue_clock_ns(uint64_t *out) {
  return lie_core_monotonic_ns(out);
}
