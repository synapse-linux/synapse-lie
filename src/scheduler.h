/* SPDX-License-Identifier: MIT */
#ifndef LIE_SCHEDULER_INTERNAL_H
#define LIE_SCHEDULER_INTERNAL_H
#include "lie/scheduler.h"
/* The core gate serializes access; no scheduler thread or allocation. */
typedef struct {
    lie_schedule_info info;
    unsigned cursor, trace_head;
    lie_schedule_event events[LIE_SCHEDULER_TRACE_CAPACITY];
} lie_scheduler;
void lie_scheduler_init(lie_scheduler *, unsigned max_active);
void lie_scheduler_count(lie_scheduler *, uint64_t *);
unsigned lie_scheduler_pick(uint32_t mask, unsigned cursor);
void lie_scheduler_record(lie_scheduler *, const lie_schedule_event *);
int lie_scheduler_next(lie_scheduler *, lie_schedule_event *);
#endif
