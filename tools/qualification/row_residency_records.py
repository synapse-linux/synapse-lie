# SPDX-License-Identifier: MIT
"""Validate bounded per-read residency snapshots. No physical-bandwidth claims."""
import errno
import struct
from pathlib import Path

HEADER = struct.Struct('<10Q2I')
RECORD = struct.Struct('<5Qq7Q5Ii')
MAGIC = 0x003131325252494c
CAPACITY = 131072


def union_ns(intervals):
    total, end = 0, 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def summary(events):
    durations = sorted(e['end'] - e['begin'] for e in events)
    quantile = lambda percent: durations[(len(durations) - 1) * percent // 100] if durations else 0
    return dict(calls=len(events), wall_sum_ns=sum(durations),
                interval_union_ns=union_ns((e['begin'], e['end']) for e in events),
                cpu_bracket_sum_ns=sum(e['cpu_ns'] for e in events),
                returned_bytes=sum(max(0, e['returned']) for e in events),
                input_operations=sum(e['input_operations'] for e in events),
                voluntary_switches=sum(e['voluntary_switches'] for e in events),
                involuntary_switches=sum(e['involuntary_switches'] for e in events),
                at_least_1ms=sum(t >= 1_000_000 for t in durations),
                at_least_10ms=sum(t >= 10_000_000 for t in durations),
                median_ns=quantile(50), p95_ns=quantile(95), p99_ns=quantile(99),
                max_ns=max(durations, default=0))


def read_frames(path, *, offset, table_bytes, keep_events=False):
    frames = []
    with Path(path).open('rb') as stream:
        while data := stream.read(HEADER.size):
            assert len(data) == HEADER.size, 'truncated frame header'
            (magic, width, count, sequence, submitted, ready, instance,
             generation, rows, elements, slot, valid) = HEADER.unpack(data)
            assert magic == MAGIC and width == RECORD.size == 128 and valid == 1
            assert 0 < count <= CAPACITY and sequence == len(frames) + 1
            assert 0 < submitted <= ready and instance and generation and slot < 8
            assert rows >= 512 and elements == rows * 160
            data = stream.read(count * width)
            assert len(data) == count * width, 'truncated records'
            events, last = [], 0
            for values in RECORD.iter_unpack(data):
                (a, b, cpu, requested, at, returned, blocks, voluntary, involuntary,
                 pre_a, pre_b, post_a, post_b, tid, pages, before, after, valid, saved_errno) = values
                assert valid == 1 and submitted <= pre_a <= pre_b <= a <= b <= post_a <= post_b <= ready
                assert a >= last and tid and requested == 320
                last = a
                assert offset <= at <= offset + table_bytes - requested and (at - offset) % 320 == 0
                assert pages == ((at % 4096 + requested + 4095) // 4096) and 1 <= pages <= 2
                assert 0 <= before < 1 << pages and 0 <= after < 1 << pages
                assert returned == 320 or (returned == -1 and saved_errno == errno.EINTR), 'read error/EOF'
                events.append(dict(begin=a, end=b, cpu_ns=cpu, requested=requested, offset=at,
                                   returned=returned, input_operations=blocks, voluntary_switches=voluntary,
                                   involuntary_switches=involuntary, before_begin=pre_a, before_end=pre_b,
                                   after_begin=post_a, after_end=post_b, tid=tid, pages=pages,
                                   before_mask=before, after_mask=after, saved_errno=saved_errno))
            groups = {'resident': [], 'partial': [], 'absent': []}
            for e in events:
                key = 'absent' if e['before_mask'] == 0 else (
                    'resident' if e['before_mask'] == (1 << e['pages']) - 1 else 'partial')
                groups[key].append(e)
            read_union = union_ns((e['begin'], e['end']) for e in events)
            sample_intervals = [(e[a], e[b]) for e in events for a, b in (
                ('before_begin', 'before_end'), ('after_begin', 'after_end'))]
            combined = union_ns(sample_intervals + [(e['begin'], e['end']) for e in events])
            assert 0 <= read_union <= combined <= ready - submitted
            item = dict(sequence=sequence, instance=instance, generation=generation, slot=slot,
                        rows=rows, elements=elements, submitted_ns=submitted, ready_ns=ready,
                        service_ns=ready-submitted, read_interval_union_ns=read_union,
                        sample_interval_union_ns=union_ns(sample_intervals),
                        sample_only_ns=combined-read_union, unobserved_service_ns=ready-submitted-combined,
                        partition_closed=True, reads=summary(events),
                        by_residency={name: summary(group) for name, group in groups.items()},
                        pages_straddled=sum(e['pages'] == 2 for e in events),
                        resident_after=sum(e['after_mask'] == (1 << e['pages']) - 1 for e in events),
                        absent_to_resident=sum(e['before_mask'] == 0 and e['after_mask'] == (1 << e['pages']) - 1 for e in events),
                        resident_to_partial_or_absent=sum(e['before_mask'] == (1 << e['pages']) - 1 and e['after_mask'] != (1 << e['pages']) - 1 for e in events),
                        worker_threads=sorted({e['tid'] for e in events}))
            assert sum(x['calls'] for x in item['by_residency'].values()) == count
            if keep_events:
                item['events'] = events
            frames.append(item)
    assert frames, 'empty event stream'
    return frames
