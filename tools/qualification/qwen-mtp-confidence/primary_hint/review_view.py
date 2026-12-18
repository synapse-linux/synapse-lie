#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the bounded mapping-only experiment without importing probe code."""
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import sys


def require(value):
    if not value:
        raise ValueError('Invalid mapping observation')


def deltas(a, b):
    x, y = a['counters'], b['counters']
    return dict(elapsed_ns=b['end']-a['end'], reads=y[0]-x[0],
                read_sectors=y[2]-x[2], writes=y[4]-x[4], write_sectors=y[6]-x[6],
                write_ms=y[7]-x[7])


def audit(rows, arm, stat):
    require(arm in ('A', 'B') and 6 <= len(rows) <= 900)
    for r in rows:
        require(type(r['start']) == type(r['end']) == int and 0 < r['start'] <= r['end'])
        require(len(r['counters']) == 11 and all(type(v) is int and v >= 0 for v in r['counters']))
    for a, b in pairwise(rows):
        require(a['end'] <= b['start'] and all(x <= y for i, (x, y) in
                enumerate(zip(a['counters'], b['counters'])) if i != 8))
    tags = [r['tag'] for r in rows]
    close = tags.index('closed')
    require(4 <= close <= len(rows)-3 and tags == ['before', 'opened'] +
            ['held']*(close-2) + ['closed'] + ['retired']*(len(rows)-close-1))
    v = rows[1]
    require(v['links'] == 0 and v['device'] == stat['device']
            and v['inode'] > 0 and v['inode'] != stat['inode']
            and v['size'] == (177280286720 if arm == 'B' else 0))
    require(rows[close-1]['start'] - v['end'] >= 37_000_000_000
            and rows[-1]['start'] - rows[close]['end'] >= 37_000_000_000)
    return dict(arm=arm, inode=v['inode'], samples=len(rows),
                setup=deltas(rows[0], v), held=deltas(v, rows[close-1]),
                retirement=deltas(rows[close-1], rows[-1]), total=deltas(rows[0], rows[-1]),
                held_peak=max(s['counters'][8] for s in rows[2:close]),
                max_gap_ns=max(b['end']-a['start'] for group in (rows[2:close], rows[close+1:])
                               for a,b in pairwise(group)))


def review(root, digest):
    raw = (root/'plan.json').read_bytes()
    require(sha256(raw).hexdigest() == digest)
    plan = json.loads(raw)
    require(sha256((root/'view.py').read_bytes()).hexdigest() == plan['assets']['probe']['sha256'])
    require(sha256((root/'review.py').read_bytes()).hexdigest() == plan['review_sha256'])
    result = {}
    last = 0
    for i, arm in enumerate('ABBA'):
        name = f'mapping-{i}-{arm}'
        meta = json.loads((root/(name+'-exit.json')).read_bytes())
        cmd = json.loads((root/(name+'-command.json')).read_bytes())
        require(meta['actual_exit_code'] == 0 and meta['error'] is None
                and 0 < meta['peak_cpu_mc'] <= 100000 and not (root/(name+'.stderr')).stat().st_size)
        require(cmd['argv'] == ['/usr/bin/python3', '-B', 'view.py', arm]
                and all(cmd['env'][k] == '-1' for k in ('HIP_VISIBLE_DEVICES',
                        'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')))
        rows = json.loads((root/(name+'.stdout')).read_bytes())
        require(rows[0]['start'] > last)
        last = rows[-1]['end']
        result[name] = audit(rows, arm, plan['model_assets']['qwen_q4']['stat'])
    require(len({r['inode'] for r in result.values()}) == 4)
    return dict(probes=result)


if __name__ == '__main__':
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
