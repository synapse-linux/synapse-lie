/* SPDX-License-Identifier: MIT */
#ifndef LIE_SCHEDULER_POLICY_H
#define LIE_SCHEDULER_POLICY_H
#include "lie/scheduler.h"
#include <string.h>

/* Multi-user clients must opt into the same policy before admitting work.
 * The library's FAIR initialization remains available to existing callers. */
#define LIE_MULTIUSER_SCHEDULE_DEFAULT LIE_SCHEDULE_COLD_EXCLUSIVE

static inline const char *lie_schedule_name(lie_schedule_mode mode) {
    switch (mode) {
    case LIE_SCHEDULE_COLD_EXCLUSIVE: return "cold-exclusive";
    case LIE_SCHEDULE_FAIR: return "fair";
    case LIE_SCHEDULE_SWEEP: return "sweep";
    }
    return NULL;
}

static inline bool lie_schedule_parse(const char *name, lie_schedule_mode *out) {
    const lie_schedule_mode modes[] = {
        LIE_SCHEDULE_COLD_EXCLUSIVE, LIE_SCHEDULE_FAIR, LIE_SCHEDULE_SWEEP
    };
    if (!name || !out) return false;
    for (size_t i = 0; i < sizeof(modes) / sizeof(*modes); ++i) {
        if (!strcmp(name, lie_schedule_name(modes[i]))) {
            *out = modes[i];
            return true;
        }
    }
    return false;
}
#endif
