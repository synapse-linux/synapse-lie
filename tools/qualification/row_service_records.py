# SPDX-License-Identifier: MIT
"""Read C17 row-service records; never interpret profiled data as throughput."""
import errno
import struct
from pathlib import Path

HEADER = struct.Struct('<10Q2I')
RECORD = struct.Struct('<4Qq2I2i3Q')
MAGIC = 0x003930325352494c
RECORD2 = struct.Struct('<4Qq2I2i3Qq4i')
MAGIC2 = int.from_bytes(b'LIRSVC02', 'little')
CAPACITY = 131072


def union_ns(intervals):
    total = 0
    end = None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def read_frames(path, *, allow_errors=False, keep_records=False):
    frames = []
    with Path(path).open('rb') as stream:
        while data := stream.read(HEADER.size):
            assert len(data) == HEADER.size, 'truncated frame header'
            (magic, width, count, sequence, submitted, ready, instance,
             generation, rows, elements, slot, valid) = HEADER.unpack(data)
            record = {MAGIC: RECORD, MAGIC2: RECORD2}.get(magic)
            assert record is not None and width == record.size and valid == 1
            assert 0 < count <= CAPACITY and sequence == len(frames) + 1
            assert 0 < submitted <= ready and instance and generation
            assert rows >= 512 and elements > 0 and elements % rows == 0
            data = stream.read(count * width)
            assert len(data) == count * width, 'truncated records'
            events = []
            last = 0
            for values in record.iter_unpack(data):
                (a, b, cpu, requested, returned, tid, kind, status, saved_errno,
                 blocks, voluntary, involuntary) = values[:12]
                identity = {}
                if record is RECORD2:
                    offset, fd, enter_cpu, exit_cpu, reserved = values[12:]
                    assert enter_cpu >= 0 and exit_cpu >= 0 and reserved == 0
                    assert kind == 0 or (fd == -1 and offset == -1)
                    identity = dict(fd=fd, offset=offset, enter_cpu=enter_cpu, exit_cpu=exit_cpu)
                assert submitted <= a <= b <= ready and a >= last
                last = a
                assert tid and kind in (0, 1) and 0 < requested <= 320
                if kind == 0:
                    assert (status == -1 and returned == -1 and saved_errno > 0) or (
                        status == 0 and 0 <= returned <= requested)
                    if not allow_errors:
                        assert (status == -1 and saved_errno == errno.EINTR) or (
                            status == 0 and returned > 0), 'unhandled read error/EOF'
                else:
                    assert returned == 160 and status in (0, 1, 2, 3)
                    if not allow_errors:
                        assert status == 0 and requested == 320, 'decode failure'
                events.append(dict(begin=a, end=b, cpu_ns=cpu, requested=requested,
                                   returned=returned, tid=tid, kind=kind, status=status,
                                   saved_errno=saved_errno, input_operations=blocks,
                                   voluntary_switches=voluntary,
                                   involuntary_switches=involuntary, **identity))
            intervals = [(e['begin'], e['end']) for e in events]
            combined = union_ns(intervals)
            service = ready - submitted
            assert 0 <= combined <= service
            kinds = {}
            for kind, name in ((0, 'pread'), (1, 'BF16_decode')):
                selected = [e for e in events if e['kind'] == kind]
                durations = sorted(e['end'] - e['begin'] for e in selected)
                percentile = lambda n: durations[(len(durations)-1)*n//100] if durations else 0
                kinds[name] = dict(
                    calls=len(selected),
                    wall_sum_ns=sum(durations),
                    interval_union_ns=union_ns([(e['begin'], e['end']) for e in selected]),
                    cpu_bracket_sum_ns=sum(e['cpu_ns'] for e in selected),
                    requested_bytes=sum(e['requested'] for e in selected),
                    returned_bytes=sum(max(0, e['returned']) for e in selected) if kind == 0 else None,
                    errors=sum(e['status'] != 0 for e in selected),
                    input_operations=sum(e['input_operations'] for e in selected),
                    voluntary_switches=sum(e['voluntary_switches'] for e in selected),
                    involuntary_switches=sum(e['involuntary_switches'] for e in selected),
                    median_ns=percentile(50), p95_ns=percentile(95), p99_ns=percentile(99),
                    max_ns=max(durations, default=0))
            assert kinds['pread']['calls'] + kinds['BF16_decode']['calls'] == count
            frames.append(dict(sequence=sequence, instance=instance, generation=generation,
                               slot=slot, rows=rows, elements=elements,
                               submitted_ns=submitted, ready_ns=ready, service_ns=service,
                               combined_interval_union_ns=combined,
                               other_service_ns=service-combined,
                               partition_closed=True, by_kind=kinds,
                               worker_threads=sorted({e['tid'] for e in events})))
            if keep_records:
                frames[-1]['records'] = events
    assert frames, 'empty event stream'
    return frames
