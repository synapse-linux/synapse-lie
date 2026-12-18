# SPDX-License-Identifier: MIT
"""Relate sampled device state to exact pread intervals without interpolating."""
import hashlib
from itertools import pairwise
import json

from primary_hint.service import records
from report import check
from row_clock.spans import clocks

PART = 'nvme0n1p2'
DRIVE = 'nvme0n1'
RULES = dict(samples=2, peak_mc=58000, composite_mc=46000, max_seconds=105)


def pace(receipt, first, reviewed_ns):
    """Check every observation, including the first time a launch became eligible."""
    samples = receipt['samples']
    wait = receipt['wait_ns']
    check(type(wait) is int and wait == reviewed_ns and len(samples) >= RULES['samples']
          and 0 < samples[-1]['ns']-samples[0]['ns'] <= wait < RULES['max_seconds']*10**9
          and samples[-1]['ns'] < first and
          all(y['ns']-x['ns'] >= 10**9 for x, y in pairwise(samples)), 'pace order')
    count = 0
    for i, row in enumerate(samples):
        temps = row['temperatures']
        check(0 < row['cpu_mc'] <= 100000 and 'temp2_input' in temps and min(temps.values()) > 0
              and type(row['inflight']) is int and row['inflight'] >= 0, 'pace sample')
        ok = (temps['temp1_input'] <= RULES['composite_mc'] and max(temps.values()) <= RULES['peak_mc']
              and row['inflight'] == 0)
        count = count+1 if ok else 0
        check(ok is row['eligible'] and (count == RULES['samples']) == (i == len(samples)-1),
              'pace predicate')
    return dict(wait_ns=wait, count=len(samples), hottest_mc=max(temps.values()),
                composite_mc=temps['temp1_input'], peak_cpu_mc=max(row['cpu_mc'] for row in samples))


def align(tickets, batches, samples):
    """A positive witness needs one entire sample inside one physical read."""
    windows = [[] for _ in tickets]
    for b in batches:
        gen, n, elapsed, peak, start = b[0], b[3], b[10], b[11], b[12]
        if gen == 1:
            continue
        check(2 <= gen <= len(tickets)+1 and n == 1 and elapsed == peak, 'not a decode read')
        windows[gen-2].append((start, start+peak))
    check(all(x['end_ns'] <= y['start_ns'] for x, y in pairwise(samples)), 'sample order')
    cursor = 0
    result = []
    for t, reads in zip(tickets, windows, strict=True):
        check(len(reads) == t['calls'], 'lost a decode batch')
        left, right = t['submitted_ns'], t['ready_ns']
        # Skip samples straddling a boundary. A missing witness never proves
        # that no request was in flight at an unsampled instant.
        seen = []
        while cursor < len(samples) and samples[cursor]['start_ns'] < right:
            s = samples[cursor]
            cursor += 1
            if left <= s['start_ns'] <= s['end_ns'] <= right and any(
                    a <= s['start_ns'] and s['end_ns'] <= b for a, b in reads):
                seen.append(s['block'][PART]['inflight'])
        result.append(dict(read_ns=t['longest_read_union_ns'], samples=len(seen),
                           inflight_max=max(seen, default=None)))
    return result


def summarize(lines, samples):
    prompt, *tickets = clocks(lines)
    calls = records(lines, 'G01_TG')
    check(len(calls) == len(tickets) and len(calls) > 0, 'call count')
    start, stop = calls[0][2], calls[-1][3]
    rows = [s for s in samples if start <= s['start_ns'] <= s['end_ns'] <= stop]
    before = [s for s in samples if s['end_ns'] <= prompt['submitted_ns']]
    sensors = [s for s in rows if s['temperatures']]
    check(len(before) > 1 and len(rows) > 1 and sensors and before[0]['temperatures'], 'sampling span')
    check(all(min(r['temperatures'].values()) > 0 for r in sensors), 'temperature sensor')
    a, b = [s['block'][PART] for s in (before[0], before[-1])]
    check(0 <= a['read_sectors'] < b['read_sectors'], 'pre-launch counter')
    active = align(tickets, records(lines, 'G01_BATCH'), rows)
    # The read signatures cover the same issued rows even where the target
    # accepts several positions in one call. Keep ticket and index boundaries.
    ids = [[gen, first, sig] for gen, first, sig, *_ in records(lines, 'G01_READ_SERVICE') if gen > 1]
    check(len(ids) == sum(t['calls'] for t in tickets), 'missing read signature')
    digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    slow = [x for x in active if x['read_ns'] >= 5_000_000]
    return dict(before_ns=before[-1]['end_ns']-before[0]['start_ns'],
                before_read_sectors=b['read_sectors']-a['read_sectors'],
                first_mc=max(before[0]['temperatures'].values()), tg_span_ns=stop-start,
                tg_calls=len(calls), tg_read_signature=digest, tg_read_count=len(ids),
                read_union_ns=sum(x['read_ns'] for x in active), slow=len(slow),
                slow_read_ns=sum(x['read_ns'] for x in slow),
                tg_inflight_peak=max(s['block'][PART]['inflight'] for s in rows),
                tg_drive_peak=max(s['block'][DRIVE]['inflight'] for s in rows),
                witnessed=sum(x['samples'] > 0 for x in active),
                positive=sum(bool(x['inflight_max']) for x in active),
                slow_witnessed=sum(x['samples'] > 0 for x in slow),
                slow_positive=sum(bool(x['inflight_max']) for x in slow),
                max_gap_ns=max(y['start_ns']-x['end_ns'] for x, y in pairwise(rows)),
                sensor_count=len(sensors), first_tg_mc=max(sensors[0]['temperatures'].values()),
                first_tg_lag_ns=sensors[0]['end_ns']-start,
                min_tg_mc=min(max(r['temperatures'].values()) for r in sensors),
                max_tg_mc=max(max(r['temperatures'].values()) for r in sensors))
