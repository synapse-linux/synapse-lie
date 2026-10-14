/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_CLOCK_H
#define LIE_CORE_CLOCK_H
#include <stdbool.h>
#include <stdint.h>

/* Internal monotonic clock seam for core queue-wait measurement. */
bool lie_core_queue_clock_ns(uint64_t *out);

#endif
