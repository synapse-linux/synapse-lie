/* SPDX-License-Identifier: MIT */
#ifndef LIE_THROUGHPUT_INTERNAL_H
#define LIE_THROUGHPUT_INTERNAL_H
#include "lie/throughput.h"
void lie_throughput_record_many(lie_phase_throughput *, uint64_t calls, uint64_t tokens,
                                uint64_t ns, bool valid, uint64_t failures);
/* Serialized by the existing owner gate; no new clock, thread or allocation. */
void lie_throughput_record(lie_phase_throughput *, uint64_t tokens,
                          uint64_t duration_ns, bool clock_valid, bool failed);
void lie_throughput_cache(lie_throughput_info *, uint64_t);
#endif
