/* SPDX-License-Identifier: MIT */
/* Deterministic timeline oracle. No model, I/O worker or performance claim. */
#include "../src/throughput.h"
#include "../src/work_clock.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static lie_work_ticket begin(lie_work_clock *c, uint64_t now) {
    lie_work_ticket t;
    assert(lie_work_clock_begin(c, now, true, &t));
    return t;
}
static uint64_t end(lie_work_clock *c, lie_work_ticket t, uint64_t now, lie_work_outcome outcome,
                    uint64_t units) {
    lie_work_elapsed e;
    assert(lie_work_clock_end(c, t, now, true, outcome, units, &e) && e.valid);
    return e.elapsed_ns;
}
static void overlap(void) {
    lie_work_clock c;
    assert(lie_work_clock_init(&c, 1));
    lie_work_ticket a = begin(&c, 100), b = begin(&c, 110);
    lie_work_clock saved = c;
    lie_work_clock_info view;
    assert(lie_work_clock_snapshot(&c, 120, true, &view));
    assert(view.active == 2 && view.union_ns == 20 && !view.completed_elapsed_ns);
    assert(lie_work_clock_snapshot(&c, 125, true, &view) && view.union_ns == 25);
    assert(!memcmp(&c, &saved, sizeof(c)));
    assert(lie_work_clock_snapshot(&c, 90, true, &view) && !view.valid);
    assert(!memcmp(&c, &saved, sizeof(c)));
    assert(end(&c, b, 140, LIE_WORK_COMPLETE, 10) == 30);
    assert(end(&c, a, 150, LIE_WORK_FAILED, 0) == 50);
    assert(c.info.valid && c.info.union_ns == 50 && c.info.completed_elapsed_ns == 80);
    assert(c.info.units == 10 && c.info.failed == 1 && c.info.completed == 2);
    a = begin(&c, 190); /* Idle gap excluded; cancellation retains real time. */
    assert(end(&c, a, 200, LIE_WORK_CANCELLED, 0) == 10);
    assert(c.info.valid && c.info.union_ns == 60 && c.info.completed_elapsed_ns == 90);
    assert(c.info.peak_active == 2 && !c.info.active && c.info.cancelled == 1);
}
static void refusals(void) {
    lie_work_clock c;
    lie_work_elapsed out = {17, true}, prior = out;
    assert(lie_work_clock_init(&c, 2));
    lie_work_ticket tickets[LIE_WORK_CLOCK_SLOTS];
    for (unsigned i = 0; i < LIE_WORK_CLOCK_SLOTS; ++i)
        tickets[i] = begin(&c, i);
    lie_work_clock saved = c;
    lie_work_ticket t = {90, 91, 92}, old = t;
    assert(!lie_work_clock_begin(&c, 500, true, &t));
    assert(!memcmp(&saved, &c, sizeof(c)) && !memcmp(&old, &t, sizeof(t)));
    lie_work_ticket wrong[] = {
        {3, tickets[0].serial, 0}, {2, 0, 0}, {2, tickets[0].serial, LIE_WORK_CLOCK_SLOTS}};
    for (unsigned i = 0; i < sizeof(wrong) / sizeof(*wrong); ++i) {
        assert(!lie_work_clock_end(&c, wrong[i], 900, true, LIE_WORK_COMPLETE, 1, &out));
        assert(!memcmp(&saved, &c, sizeof(c)) && !memcmp(&out, &prior, sizeof(out)));
    }
    assert(!lie_work_clock_end(&c, tickets[0], 900, true, (lie_work_outcome)9, 1, &out));
    assert(!memcmp(&saved, &c, sizeof(c)));
    end(&c, tickets[0], 32, LIE_WORK_COMPLETE, 0);
    t = begin(&c, 33);
    assert(t.slot == tickets[0].slot && t.serial != tickets[0].serial);
    saved = c;
    assert(!lie_work_clock_end(&c, tickets[0], 999, true, LIE_WORK_COMPLETE, 0, &out));
    assert(!memcmp(&saved, &c, sizeof(c)));
    for (unsigned i = 1; i < LIE_WORK_CLOCK_SLOTS; ++i)
        end(&c, tickets[i], 40, LIE_WORK_COMPLETE, 0);
    end(&c, t, 40, LIE_WORK_COMPLETE, 0);
    assert(c.info.union_ns == 40 && c.info.valid && !c.info.active);
    c.serial = UINT64_MAX;
    saved = c;
    assert(!lie_work_clock_begin(&c, 42, true, &t) && !memcmp(&saved, &c, sizeof(c)));
}
static void clock_faults(void) {
    lie_work_clock c;
    lie_work_elapsed e;
    lie_work_ticket t;
    assert(lie_work_clock_init(&c, 3));
    t = begin(&c, 20);
    assert(lie_work_clock_end(&c, t, 10, true, LIE_WORK_CANCELLED, 0, &e));
    assert(!e.valid && !c.info.valid && !c.info.active && c.info.cancelled == 1);
    assert(lie_work_clock_init(&c, 4));
    assert(lie_work_clock_begin(&c, 0, false, &t));
    assert(lie_work_clock_end(&c, t, 10, true, LIE_WORK_COMPLETE, 5, &e));
    assert(!e.valid && !c.info.valid && !c.info.active && c.info.units == 5);
    assert(lie_work_clock_init(&c, 5));
    t = begin(&c, 0);
    assert(lie_work_clock_end(&c, t, 0, false, LIE_WORK_FAILED, 0, &e));
    assert(!e.valid && !c.info.active && c.info.failed == 1);
    assert(lie_work_clock_init(&c, 6));
    lie_work_ticket b = begin(&c, 0);
    t = begin(&c, 0);
    end(&c, t, UINT64_MAX, LIE_WORK_COMPLETE, UINT64_MAX);
    end(&c, b, UINT64_MAX, LIE_WORK_COMPLETE, 1);
    assert(!c.info.valid && c.info.completed_elapsed_ns == UINT64_MAX);
    assert(c.info.union_ns == UINT64_MAX && c.info.units == UINT64_MAX && !c.info.active);
}
static void interval_oracle(void) {
    /* Independent discrete coverage oracle, unlike the event-ledger algorithm.
     * With integer endpoints, counting covered unit cells is the exact union. */
    unsigned char covered[8192] = {0};
    uint64_t started[LIE_WORK_CLOCK_SLOTS] = {0}, elapsed = 0;
    lie_work_ticket active[LIE_WORK_CLOCK_SLOTS] = {0};
    lie_work_clock c;
    assert(lie_work_clock_init(&c, 7));
    uint32_t rng = 91;
    uint64_t now = 0;
    for (unsigned event = 0; event < 2000; ++event) {
        rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
        unsigned slot = (rng >> 17) % LIE_WORK_CLOCK_SLOTS;
        now += (rng >> 29) % 3;
        if (active[slot].serial) {
            elapsed += end(&c, active[slot], now, LIE_WORK_COMPLETE, 1);
            for (uint64_t k = started[slot]; k < now; ++k)
                covered[k] = 1;
            active[slot].serial = 0;
        } else {
            active[slot] = begin(&c, now);
            started[slot] = now;
        }
    }
    for (unsigned i = 0; i < LIE_WORK_CLOCK_SLOTS; ++i)
        if (active[i].serial) {
            elapsed += end(&c, active[i], now, LIE_WORK_COMPLETE, 1);
            for (uint64_t k = started[i]; k < now; ++k)
                covered[k] = 1;
        }
    uint64_t oracle = 0;
    for (unsigned i = 0; i < sizeof(covered); ++i)
        oracle += covered[i];
    assert(c.info.valid && !c.info.active && c.info.union_ns == oracle);
    assert(c.info.completed_elapsed_ns == elapsed && elapsed > oracle);
}
static void serial_compatibility(void) {
    lie_work_clock c;
    assert(lie_work_clock_init(&c, 8));
    lie_phase_throughput phase = {.valid = true};
    for (unsigned i = 0; i < 40; ++i) {
        uint64_t start = 100 * i, duration = i + 1;
        lie_work_ticket t = begin(&c, start);
        end(&c, t, start + duration, LIE_WORK_COMPLETE, i);
        lie_throughput_record(&phase, i, duration, true, false);
    }
    assert(c.info.valid && c.info.union_ns == phase.duration_ns);
    assert(c.info.units == phase.tokens && c.info.completed == phase.calls);
    assert(c.info.completed_elapsed_ns == c.info.union_ns);
}
int main(void) {
    overlap();
    refusals();
    clock_faults();
    interval_oracle();
    serial_compatibility();
    puts("work interval clock: overlap, stale tickets, faults and serial parity pass (CPU only)");
}
