#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent complete-array replay; synthetic primitive, no model quality gate."""
import array
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys


def review(base):
    records = [json.loads(line) for line in (base / 'fixture.jsonl').read_text().splitlines()]
    cases = {row['case']: row for row in records if 'case' in row}
    final = records[-1]
    assert final['passed'] is True and len(cases) == final['cases'] == 32
    assert final['negative_controls'] == 64 and final['array_pairs'] == 256
    slots = set()
    with gzip.open(base / 'arrays.gz', 'rb') as stream:
        while header := stream.read(40):
            assert len(header) == 40
            test, n, slot, width, count = struct.unpack('<5Q', header)
            assert test in cases and cases[test]['rows'] == n and slot < 8 and width == 4
            assert (test, slot) not in slots
            slots.add((test, slot))
            vh = cases[test]['vh']
            active = vh * 128 * (128 if slot % 2 == 0 else n)
            assert count == active + 32
            a, b = bytearray(), bytearray()
            for offset in range(0, count * 4, 16384):
                length = min(16384, count * 4 - offset)
                x, y = stream.read(length), stream.read(length)
                assert len(x) == len(y) == length
                a.extend(x)
                b.extend(y)
            assert a == b
            assert a[:64] == a[-64:] == b'\xa5' * 64
            floats = array.array('f')
            floats.frombytes(a[64:-64])
            assert len(floats) == active
            assert all(map(math.isfinite, floats))
            b[64 + active // 2 * 4] ^= 1
            assert a != b  # The exact comparator rejects an interior single-bit defect.
    assert len(slots) == 256
    timing = {w: [r['milliseconds'] / r['calls'] for r in records
                  if r.get('window') == w and r.get('warmup') is False] for w in (4, 8)}
    assert all(len(v) == 6 and all(x > 0 for x in v) for v in timing.values())
    medians = {w: statistics.median(v) for w, v in timing.items()}
    return {'passed': True, 'scope': 'synthetic GDN recurrence only',
            'cases': 32, 'continuations_per_case': 2, 'complete_array_pairs': 256,
            'negative_controls': 256, 'exact_to_retained_parent': True,
            'timing_samples_ms_per_call': timing, 'medians_ms': medians,
            'latency_change_percent': (medians[8] / medians[4] - 1) * 100,
            'arrays_sha256': hashlib.file_digest((base / 'arrays.gz').open('rb'), 'sha256').hexdigest(),
            'whole_model_speed_claim': False}


if __name__ == '__main__':
    base = Path(sys.argv[1])
    try:
        result = review(base)
    except Exception as exc:
        result = {'passed': False, 'error': repr(exc)}
    (base / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
