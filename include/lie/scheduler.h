/* SPDX-License-Identifier: MIT */
#ifndef LIE_SCHEDULER_H
#define LIE_SCHEDULER_H
#include "lie/executor.h"
#include <stdbool.h>

#define LIE_SCHEDULER_ABI 1u
#define LIE_SCHEDULER_ROWS 8u
#define LIE_SCHEDULER_TRACE_CAPACITY 128u

/* FAIR reconsiders decode after each owner action and rotates preparation/
 * prefill jobs. SWEEP preserves the previous prefill-all-then-decode control.
 * COLD_EXCLUSIVE serializes prompts across chunks and asynchronous waits.
 * Only a cold prompt pauses decode. Validated suffixes keep their turn
 * without pausing decode. A full restore needs no prefill turn.
 * A direct core starts in FAIR with one slot and COLD_EXCLUSIVE with two
 * through eight slots. The server requests COLD_EXCLUSIVE even at C1.
 * The owner never preempts a running operation to switch phases. */
typedef enum {
    LIE_SCHEDULE_FAIR, LIE_SCHEDULE_SWEEP, LIE_SCHEDULE_COLD_EXCLUSIVE
} lie_schedule_mode;
typedef enum {
    LIE_TRACE_ADMITTED, LIE_TRACE_PREFILL_BEGIN, LIE_TRACE_PREFILL_END,
    LIE_TRACE_DECODE_BEGIN, LIE_TRACE_DECODE_END,
    LIE_TRACE_OUTPUT_BLOCKED, LIE_TRACE_OUTPUT_RESUMED,
    LIE_TRACE_CAPTURE_BEGIN, LIE_TRACE_CAPTURE_END,
    LIE_TRACE_RESTORE_BEGIN, LIE_TRACE_RESTORE_END, LIE_TRACE_RETIRED,
    LIE_TRACE_COLD_PREFILL_ACQUIRED, LIE_TRACE_COLD_PREFILL_RELEASED,
    LIE_TRACE_PREFILL_REUSED
} lie_trace_kind;
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint64_t serial, timestamp_ns, duration_ns;
    lie_trace_kind kind;
    lie_status status;
    uint32_t rows;
    bool clock_valid;
    /* Stable per-admission IDs, not pointers or reusable job-slot numbers.
     * Begin describes intended work; end reports validated completed work.
     * Failure retains the last confirmed frontier, not proof of no GPU work. */
    uint64_t jobs[LIE_SCHEDULER_ROWS];
    uint32_t positions[LIE_SCHEDULER_ROWS], tokens[LIE_SCHEDULER_ROWS];
    lie_status outcomes[LIE_SCHEDULER_ROWS];
} lie_schedule_event;
typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_schedule_mode mode;
    uint64_t revision, turns, owner_actions, decode_dispatches;
    uint64_t trace_records, trace_dropped;
    uint32_t trace_pending;
    bool trace_enabled, counters_exact;
} lie_schedule_info;
#ifdef __cplusplus
extern "C" {
#endif
void lie_schedule_info_init(lie_schedule_info *);
void lie_schedule_event_init(lie_schedule_event *);
#ifdef __cplusplus
}
#endif
#endif
