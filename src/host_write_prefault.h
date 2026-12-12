/* SPDX-License-Identifier: MIT */
#ifndef LIE_HOST_WRITE_PREFAULT_INTERNAL_H
#define LIE_HOST_WRITE_PREFAULT_INTERNAL_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

typedef enum {
    LIE_PREFAULT_RESIDENT_HINT=1,
    LIE_PREFAULT_PREPARED=2,
    LIE_PREFAULT_QUERY_UNAVAILABLE=3,
    LIE_PREFAULT_ADVICE_UNAVAILABLE=4,
    LIE_PREFAULT_REFUSED=5
} lie_host_prefault_reason;
typedef struct {
    uint32_t reason,page_bytes;
    int32_t system_error;
    uint64_t advised_bytes;
} lie_host_prefault_result;

/* Private, allocation-free hint over a caller-owned writable payload.
 * Probe the middle page of an actual upcoming copy span. Residency is only
 * a hint: a resident probe keeps the unchanged copy even if other pages are
 * cold or CoW. An unavailable query/advice also keeps that fallback. Resource
 * or hardware errors refuse before any device submission. No byte changes,
 * persistent state, pin, thread, FD or stream are introduced. */
lie_status lie_host_write_prefault_if_cold(void *payload,size_t bytes,
    const void *copy_span,size_t copy_bytes,lie_host_prefault_result *,lie_error *);
#endif
