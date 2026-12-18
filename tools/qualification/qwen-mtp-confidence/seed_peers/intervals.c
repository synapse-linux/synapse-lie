/* SPDX-License-Identifier: MIT */
/* One cohort, one consumer thread. Use the public scheduler trace and
 * drain on the client thread. Emit only after the benchmark sample. */
#include "lie/core.h"
#include "lie/events.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local struct {
    lie_core *core;
    lie_schedule_event records[1024];
    size_t count;
} trace;

lie_status __real_lie_core_diagnostics_enable(lie_core *, bool, lie_error *);
lie_status __real_lie_core_diagnostics_snapshot(lie_core *, lie_diagnostics_info *, lie_error *);
lie_flow_status __real_lie_job_event_drain(lie_job *);

static void drain(void) {
    lie_schedule_event e;
    lie_schedule_event_init(&e);
    int rc;
    while ((rc = lie_core_trace_next(trace.core, &e)) == 1) {
        if (trace.count >= sizeof(trace.records)/sizeof(trace.records[0]) ||
            e.serial != trace.count+1 || !e.clock_valid || !e.rows ||
            e.rows > LIE_SCHEDULER_ROWS)
            abort();
        trace.records[trace.count++] = e;
    }
    if (rc) abort();
}

lie_status __wrap_lie_core_diagnostics_enable(lie_core *core, bool on, lie_error *error) {
    lie_status status = __real_lie_core_diagnostics_enable(core, on, error);
    if (status != LIE_OK || !on) return status;
    const char *policy = getenv("G01_COHORT_POLICY");
    if (trace.core || !policy) abort();
    if (!strcmp(policy, "cold-exclusive")) {
        if (lie_core_set_schedule_mode(core, LIE_SCHEDULE_COLD_EXCLUSIVE, error) != LIE_OK)
            abort();
    } else if (strcmp(policy, "inherited")) {
        abort();
    }
    trace.core = core;
    return lie_core_trace_enable(core, true, error);
}

lie_flow_status __wrap_lie_job_event_drain(lie_job *job) {
    if (trace.core) drain();
    return __real_lie_job_event_drain(job);
}

lie_status __wrap_lie_core_diagnostics_snapshot(lie_core *core, lie_diagnostics_info *out,
                                                lie_error *error) {
    lie_status status = __real_lie_core_diagnostics_snapshot(core, out, error);
    if (status != LIE_OK || !trace.core) return status;
    if (trace.core != core) abort();
    drain();
    lie_schedule_info info;
    lie_schedule_info_init(&info);
    if (lie_core_schedule_snapshot(core, &info, error) != LIE_OK || !info.trace_enabled ||
        !info.counters_exact || info.trace_pending || info.trace_dropped ||
        trace.count != info.trace_records || !trace.count)
        abort();
    fprintf(stderr, "G01_INTERVALS [%u,%zu,%" PRIu64 ",%" PRIu64 "]\n",
            (unsigned)info.mode, trace.count, info.trace_dropped, info.decode_dispatches);
    for (size_t i = 0; i < trace.count; ++i) {
        const lie_schedule_event *e = &trace.records[i];
        fprintf(stderr, "G01_EVENT [%" PRIu64 ",%u,%" PRIu64 ",%" PRIu64 ",%d,[",
                e->serial, (unsigned)e->kind, e->timestamp_ns, e->duration_ns, (int)e->status);
        for (size_t k = 0; k < e->rows; ++k)
            fprintf(stderr, "%s[%" PRIu64 ",%u,%u,%d]", k ? "," : "", e->jobs[k],
                    e->positions[k], e->tokens[k], (int)e->outcomes[k]);
        fputs("]]\n", stderr);
    }
    trace.core = NULL;
    return status;
}
