# SPDX-License-Identifier: MIT
"""Bound time in read calls during a PLE wait without adding parallel durations."""
from itertools import pairwise

from primary_hint.service import records
from report import check
from row_clock.spans import clocks, union


def overlap(lines):
    first, *decode = clocks(lines)
    stage, = records(lines, 'G01_PLE')
    submit, ready = stage[4:6]
    left, right = stage[8:10]
    check((submit, ready) == (first['submitted_ns'], first['ready_ns'])
          and right >= left >= 0 and (ready <= right or left == right == 0), 'wait interval')

    # Only the longest pread in each PP batch has an individual timestamp.
    # All other reads fit within the enclosing service interval. After the
    # hint, none of them may have occurred before the advice finished.
    batches = records(lines, 'G01_BATCH')
    service = records(lines, 'G01_READ_SERVICE')
    active, longest, advice = [], [], []
    for i, batch in enumerate(batches):
        if batch[0] != 1:
            continue
        a, b = batch[5:7]
        end = service[i][5] if service else a
        peak, offset = batch[-2:]
        check(a <= end <= b and (not peak or offset >= end), 'service order')
        active.append((end, b))
        advice.append((a, end))
        if peak:
            longest.append((offset, offset+peak))

    def inside(intervals):
        return union((max(a, left), min(b, right)) for a, b in intervals
                     if max(a, left) < min(b, right))

    lower, upper = inside(longest), inside(active)
    check(0 <= lower <= upper <= right-left, 'read bounds')
    # Singleton TG batches have the complete pread interval. Their lifetime
    # can overlap other work before the owner explicitly waits.
    tg = sum(t['ready_ns']-t['submitted_ns'] for t in decode)
    reads = sum(t['longest_read_union_ns'] for t in decode)
    check(reads <= tg and all(t['submitted_ns'] >= p['collected_ns']
                              for p, t in pairwise([first]+decode)), 'TG order')
    return dict(wait_ns=right-left, lower_ns=lower, upper_ns=upper,
                worker_ns=inside(active+advice), setup_ns=inside(advice),
                lifetime_ns=ready-submit, tg_lifetime_ns=tg, tg_read_ns=reads)


def bracket(samples, start, end):
    """Bracket the whole prompt ticket with completed external samples."""
    check(0 < start < end and all(0 < s['start_ns'] <= s['end_ns'] for s in samples)
          and all(v['end_ns'] <= w['start_ns'] for v, w in zip(samples, samples[1:])),
          'invalid sampling clock')
    before = [s for s in samples if s['end_ns'] <= start]
    after = [s for s in samples if s['start_ns'] >= end]
    check(before and after, 'no complete bracket')
    lo, hi = before[-1], after[0]

    def delta(a, b, key):
        check(type(a[key]) is type(b[key]) is int and b[key] >= a[key] >= 0, 'counter '+key)
        return b[key]-a[key]

    device = 'nvme0n1p2'
    block = [s['block'][device] for s in (lo, hi)]
    return dict(lead_ns=start-lo['start_ns'], lag_ns=hi['end_ns']-end,
                sectors=delta(*block, 'read_sectors'), read_ms=delta(*block, 'read_ms'),
                read_ios=delta(*block, 'read_ios'), write_ios=delta(*block, 'write_ios'),
                write_sectors=delta(*block, 'write_sectors'),
                process_bytes=delta(lo['process'], hi['process'], 'read_bytes'),
                pressure_us=delta(lo['io_pressure_us'], hi['io_pressure_us'], 'some'))
