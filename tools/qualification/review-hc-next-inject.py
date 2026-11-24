#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent full-array replay of materialized HC norm and next injection."""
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
    records = [json.loads(x) for x in (base / 'fixture.jsonl').read_text().splitlines()]
    cases = {r['case']: r for r in records if 'case' in r}
    assert records[-1] == {'passed': True, 'cases': 13, 'array_pairs': 104,
                           'negative_controls': 104, 'model_inference': False}
    assert len(cases) == 13
    seen = set()
    with gzip.open(base / 'arrays.gz', 'rb') as stream:
        while header := stream.read(40):
            assert len(header) == 40
            test, rows, slot, width, count = struct.unpack('<5Q', header)
            assert test in cases and rows == cases[test]['rows'] and slot < 8
            assert (test, slot) not in seen
            seen.add((test, slot))
            active = rows * (12 if slot % 4 == 3 else 10240)
            assert width == (2 if slot % 4 == 2 else 4) and count == active + 32
            a, b = bytearray(), bytearray()
            for offset in range(0, count * width, 16384):
                length = min(16384, count * width - offset)
                x, y = stream.read(length), stream.read(length)
                assert len(x) == len(y) == length
                a.extend(x)
                b.extend(y)
            assert a == b
            guard = 16 * width
            assert a[:guard] == a[-guard:] == b'\xa5' * guard
            values = array.array('f' if width == 4 else 'H')
            values.frombytes(a[guard:-guard])
            assert len(values) == active
            if width == 4:
                assert all(map(math.isfinite, values))
            else:
                assert all(v & 0x7c00 != 0x7c00 for v in values)
            b[guard + active // 2 * width] ^= 1
            assert a != b
    assert len(seen) == 104
    samples = {name: [r['milliseconds'] / r['calls'] for r in records
                     if r.get('fused') is fused and r.get('warmup') is False]
               for name, fused in [('separate', False), ('fused', True)]}
    assert all(len(v) == 6 and all(x > 0 for x in v) for v in samples.values())
    medians = {k: statistics.median(v) for k, v in samples.items()}
    with (base / 'arrays.gz').open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'passed': True, 'scope': 'synthetic HC combine/norm plus next injection',
            'complete_array_pairs': 104, 'negative_controls': 104,
            'exact_to_retained_parent': True, 'in_place_current_to_next_partials': True,
            'timing_samples_ms_per_chain': samples, 'medians_ms': medians,
            'latency_change_percent': (medians['fused'] / medians['separate'] - 1) * 100,
            'arrays_sha256': digest, 'whole_model_speed_claim': False}


if __name__ == '__main__':
    base = Path(sys.argv[1])
    try:
        result = review(base)
    except Exception as exc:
        result = {'passed': False, 'error': repr(exc)}
    (base / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
