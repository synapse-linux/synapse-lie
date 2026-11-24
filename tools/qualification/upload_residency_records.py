# SPDX-License-Identifier: MIT
"""Check link-only upload observations against their complete packed bitmaps."""
import hashlib
import json
from pathlib import Path


def check(prefix, expected):
    prefix = Path(prefix)
    log, bitfile = Path(str(prefix) + '.jsonl'), Path(str(prefix) + '.bits')
    records = [json.loads(line) for line in log.read_text().splitlines()]
    header = records[0]
    assert header['schema'] == 'lie.upload-residency.v1' and header['payload_touched'] is False
    for key, value in expected.items():
        assert header[key] == value, key
    size, pages, packed = (header[k] for k in ('bytes', 'pages', 'bitmap_bytes'))
    assert pages == (size + 4095) // 4096 and packed == (pages + 7) // 8
    offset, length = header['ple_offset'], header['ple_bytes']
    assert offset >= 0 and length > 0 and offset % 4096 == length % 4096 == 0
    assert offset + length <= size
    low, count = offset // 4096, length // 4096
    mask = (1 << count) - 1
    snapshots = [x for x in records if 'snapshot' in x]
    assert len(snapshots) == 4
    assert [x['phase'] for x in snapshots] == ['before-upload', 'after-upload-finish',
                                             'after-upload-close', 'process-exit']
    data = bitfile.read_bytes()
    assert len(data) == len(snapshots) * packed
    previous, end = 0, 0
    for i, x in enumerate(snapshots):
        assert x['snapshot'] == i and x['valid'] is True
        assert end < x['begin_ns'] <= x['end_ns']
        end = x['end_ns']
        all_pages = int.from_bytes(data[i * packed:(i + 1) * packed], 'little')
        assert not all_pages >> pages
        ple = (all_pages >> low) & mask
        assert all_pages.bit_count() == x['resident_pages']
        assert ple.bit_count() == x['ple_resident_pages']
        assert x['ple_lost_since_previous'] == ((previous & ~ple).bit_count() if i else 0)
        assert x['ple_gained_since_previous'] == ((ple & ~previous).bit_count() if i else 0)
        previous = ple
        for name in ['meminfo', 'vmstat', 'memory_pressure', 'process_io']:
            assert x[name], 'missing memory counter set'
        assert 0 <= x['direct_pread_calls'] <= x['pread_calls']
    copies = [x for x in records if x.get('copy')]
    advice = [x for x in records if 'advice' in x]
    last = snapshots[-1]
    assert copies and len(copies) == last['copy_calls'] and len(advice) == last['advice_calls']
    assert all(x['shard'] == 0 and 0 <= x['offset'] <= size and
               0 < x['bytes'] <= size - x['offset'] for x in copies)
    assert sum(x['bytes'] for x in copies) == last['copy_bytes']
    def overlap(start, n):
        return max(0, min(start + n, offset + length) - max(start, offset))
    assert sum(overlap(x['offset'], x['bytes']) for x in copies) == last['copy_ple_overlap']
    dontneed = [x for x in advice if x['advice'] == 4]  # Linux POSIX_FADV_DONTNEED.
    assert len(dontneed) == last['dontneed_calls']
    assert sum(overlap(x['offset'], x['bytes'] or size - x['offset']) for x in dontneed) == last['dontneed_ple_overlap']
    assert last['pread_calls'] > 0 and last['pread_returned_bytes'] >= last['copy_bytes']
    assert all(x['copy_calls'] == last['copy_calls'] and x['pread_calls'] == last['pread_calls']
               for x in snapshots[1:])
    def digest(p):
        with p.open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(header=header, snapshots=snapshots, copy_ranges=copies, advice=advice,
                log_sha256=digest(log), bitmap_sha256=digest(bitfile),
                all_bitmaps_and_counters_reconciled=True,
                physical_IO_attributed=False, cache_reclaim_cause_proven=False,
                performance_assessed=False)
