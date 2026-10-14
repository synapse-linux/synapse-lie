/* SPDX-License-Identifier: MIT */
#include "work_clock.h"
#include <stddef.h>

static bool add(uint64_t *to, uint64_t value) {
    if (value > UINT64_MAX - *to) {
        *to = UINT64_MAX;
        return false;
    }
    *to += value;
    return true;
}
bool lie_work_clock_init(lie_work_clock *c, uint64_t domain) {
    if (!c || !domain)
        return false;
    *c = (lie_work_clock){.domain = domain, .info.valid = true};
    return true;
}
static bool advance(lie_work_clock *c, uint64_t now, bool valid) {
    bool ordered = valid && (!c->have_sample || !c->last_valid || now >= c->last);
    if (c->have_sample && c->info.active) {
        if (!ordered || !c->last_valid)
            c->info.valid = false;
        else
            c->info.valid &= add(&c->info.union_ns, now - c->last);
    }
    c->info.valid &= ordered;
    c->have_sample = true;
    c->last_valid = ordered;
    if (valid)
        c->last = now;
    return ordered;
}
bool lie_work_clock_begin(lie_work_clock *c, uint64_t now, bool valid, lie_work_ticket *out) {
    if (!c || !c->domain || !out || c->serial == UINT64_MAX)
        return false;
    unsigned i = 0;
    for (; i < LIE_WORK_CLOCK_SLOTS && c->slots[i].serial; ++i) {
    }
    if (i == LIE_WORK_CLOCK_SLOTS)
        return false;
    bool sample = advance(c, now, valid);
    c->slots[i].start = now;
    c->slots[i].valid = sample;
    c->slots[i].serial = ++c->serial;
    c->info.valid &= add(&c->info.started, 1);
    ++c->info.active;
    if (c->info.active > c->info.peak_active)
        c->info.peak_active = c->info.active;
    *out = (lie_work_ticket){c->domain, c->serial, i};
    return true;
}
bool lie_work_clock_end(lie_work_clock *c, lie_work_ticket t, uint64_t now, bool valid,
                        lie_work_outcome outcome, uint64_t units, lie_work_elapsed *out) {
    if (!c || !c->domain || !out || t.domain != c->domain || !t.serial ||
        t.slot >= LIE_WORK_CLOCK_SLOTS || c->slots[t.slot].serial != t.serial ||
        outcome < LIE_WORK_COMPLETE || outcome > LIE_WORK_FAILED)
        return false;
    bool sample = advance(c, now, valid);
    bool elapsed_valid = sample && c->slots[t.slot].valid && now >= c->slots[t.slot].start;
    uint64_t duration = elapsed_valid ? now - c->slots[t.slot].start : 0;
    if (elapsed_valid)
        c->info.valid &= add(&c->info.completed_elapsed_ns, duration);
    else
        c->info.valid = false;
    c->info.valid &= add(&c->info.completed, 1);
    c->info.valid &= add(&c->info.units, units);
    if (outcome == LIE_WORK_CANCELLED)
        c->info.valid &= add(&c->info.cancelled, 1);
    if (outcome == LIE_WORK_FAILED)
        c->info.valid &= add(&c->info.failed, 1);
    --c->info.active;
    c->slots[t.slot].serial = 0;
    *out = (lie_work_elapsed){duration, elapsed_valid};
    return true;
}
bool lie_work_clock_snapshot(const lie_work_clock *c, uint64_t now, bool valid,
                             lie_work_clock_info *out) {
    if (!c || !c->domain || !out)
        return false;
    lie_work_clock_info info = c->info;
    if (info.active) {
        if (!valid || !c->last_valid || now < c->last)
            info.valid = false;
        else
            info.valid &= add(&info.union_ns, now - c->last);
    }
    *out = info;
    return true;
}
