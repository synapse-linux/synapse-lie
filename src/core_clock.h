/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_CLOCK_H
#define LIE_CORE_CLOCK_H
#include <stdbool.h>
#include <stdint.h>

/* One checked monotonic clock for owner and queue timing. */
bool lie_core_monotonic_ns(uint64_t *out);
/* Separate seam for queue-wait fault injection. */
bool lie_core_queue_clock_ns(uint64_t *out);

#endif
