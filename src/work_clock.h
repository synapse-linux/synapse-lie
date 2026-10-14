/* SPDX-License-Identifier: MIT */
#ifndef LIE_WORK_CLOCK_H
#define LIE_WORK_CLOCK_H
#include <stdbool.h>
#include <stdint.h>

/* Internal single-owner ledger for overlapping work. Caller timestamps come
 * from the same monotonic source as the core metrics. No timer/thread/allocation
 * is introduced here. This does NOT change the completed-call throughput ABI.
 * A phase's interval union and per-request elapsed time are different measures;
 * neither is device-only time, owner service time, or a partition of another
 * phase. Never feed this union into diagnostics_service's serial sum. */
#define LIE_WORK_CLOCK_SLOTS 32u
typedef struct {
    uint64_t domain, serial;
    uint32_t slot;
} lie_work_ticket;
typedef enum { LIE_WORK_COMPLETE, LIE_WORK_CANCELLED, LIE_WORK_FAILED } lie_work_outcome;
typedef struct {
    uint64_t started, completed, cancelled, failed, units;
    uint64_t union_ns, completed_elapsed_ns;
    uint32_t active, peak_active;
    bool valid;
} lie_work_clock_info;
typedef struct {
    uint64_t elapsed_ns;
    bool valid;
} lie_work_elapsed;
typedef struct {
    uint64_t domain, serial, last;
    bool have_sample, last_valid;
    lie_work_clock_info info;
    struct {
        uint64_t serial, start;
        bool valid;
    } slots[LIE_WORK_CLOCK_SLOTS];
} lie_work_clock;

/* A nonzero domain must be unique across this owner's ledger lifetimes.
 * Initialize only before use, never over active tickets. Serial exhaustion
 * refuses further admission instead of wrapping into stale identities. */
bool lie_work_clock_init(lie_work_clock *, uint64_t domain);
/* Capacity/argument refusal preserves ledger and output. A missing/backward
 * clock invalidates timing but still admits/tracks work and its retirement. */
bool lie_work_clock_begin(lie_work_clock *, uint64_t now, bool clock_valid, lie_work_ticket *);
/* A valid ticket retires exactly once even on a clock fault. Stale/foreign
 * tickets or invalid outcome refuse without changing ledger or output. Failed
 * and cancelled work retain their elapsed intervals. Units are only those
 * independently confirmed by the caller; the ledger infers no completion. */
bool lie_work_clock_end(lie_work_clock *, lie_work_ticket, uint64_t now, bool clock_valid,
                        lie_work_outcome, uint64_t units, lie_work_elapsed *);
/* Includes the still-active union up to now, without collecting work, resetting
 * a window or advancing the authoritative clock. Repeated snapshots are pure.
 * completed_elapsed_ns excludes live work and may exceed union_ns with overlap.
 * While work is active, a bad snapshot clock invalidates that snapshot only,
 * not retained evidence. A fully retired ledger needs no new clock sample. */
bool lie_work_clock_snapshot(const lie_work_clock *, uint64_t now, bool clock_valid,
                             lie_work_clock_info *);
#endif
