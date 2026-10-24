#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host-only discriminator checks for the three-arm indexer measurement."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import struct

path = Path(__file__).with_name('review-indexer-float-carry.py')
spec = importlib.util.spec_from_file_location('carry_review', path)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
oracle = review.oracle
rejected = []


def reject(name, fn):
    try:
        fn()
    except (ValueError, KeyError, IndexError):
        rejected.append(name)
    else:
        raise AssertionError('Accepted defect: ' + name)


source = path.with_name('indexer-query-pair-gpu.cpp').read_text()
text = source.split('static constexpr Spec long_cases[]={', 1)[1].split('};', 1)[0]
actual = [tuple(map(int, v.split(','))) for v in re.findall(r'\{([0-9, ]+)\}', text)]
assert actual == review.LONG_CASES
for case in review.LONG_CASES:
    review.proof.rows(case)
assert len(review.logical_records()) == 207
assert sum(kind != 'timed-reference' for kind, _, _ in review.logical_records()) == 39
# Every measured arm position and pairwise precedence occurs equally often.
orders = [review.ORDERS[i % 6] for i in range(2, 14)]
for arm in range(3):
    for position in range(3):
        assert sum(order[position] == arm for order in orders) == 4
    for other in range(arm):
        assert sum(order.index(arm) < order.index(other) for order in orders) == 6

h = dict(rows=3, blocks=8, words=1, start=2, first=0, ratio=1, budget=2)
q = bytearray(oracle.QGUARD + bytes(3 * 512 * 4) + oracle.QGUARD)
k = bytearray(oracle.KGUARD + bytes(8 * 128 * 2) + oracle.KGUARD)
for t in range(3):
    for head in range(4):
        struct.pack_into('<f', q, (oracle.G + (t * 4 + head) * 128 + head + 3) * 4,
                         (t + 1) * (head + 1) / 16.)
for b in range(8):
    for d in range(128):
        struct.pack_into('<e', k, (oracle.G + b * 128 + d) * 2, (b + 1) * (d + 1) / 32.)
scores = bytearray(oracle.POISON * (3 * 8 + 2 * oracle.G))
masks = bytearray(oracle.POISON * (3 + 2 * oracle.G))
for t in range(3):
    for b in range(t + 3):
        struct.pack_into('<f', scores, (oracle.G + t * 8 + b) * 4, oracle.score(q, k, t, b)[0])
    struct.pack_into('<I', masks, (oracle.G + t) * 4, (1 << (t + 1)) | (1 << (t + 2)))
review.validate(h, q, k, [scores] * 3, [masks] * 3)
reject('missing third arm', lambda: review.validate(h, q, k, [scores] * 2, [masks] * 3))
for arm in (1, 2):
    for kind, array in (('scores', scores), ('masks', masks)):
        broken = bytearray(array)
        broken[oracle.G * 4] ^= 1
        ss, mm = [scores] * 3, [masks] * 3
        (ss if kind == 'scores' else mm)[arm] = broken
        reject(f'one-bit {kind} arm {arm}', lambda: review.validate(h, q, k, ss, mm))
broken = bytearray(masks)
broken[oracle.G * 4] ^= 1
reject('matching wrong three-arm ranking', lambda: review.validate(h, q, k, [scores] * 3, [broken] * 3))
reject('changed first-token causality', lambda: review.validate(dict(h, first=1), q, k, [scores] * 3, [masks] * 3))
# Check a partial final archive block and reject a truncated third arm.
size = 16384 + 31
arms = [bytes([i + 1]) * size for i in range(3)]
raw = b''.join(arm[at:at + 16384] for at in range(0, size, 16384) for arm in arms)
assert review.interleaved(io.BytesIO(raw), size) == arms
reject('short third archive arm', lambda: review.interleaved(io.BytesIO(raw[:-1]), size))

logs = [dict(record=i, kind=kind, rows=s[0], exact=True, guards=True, immutable=True)
        for i, (kind, s, _) in enumerate(review.logical_records()) if kind != 'timed-reference']
logs.append(dict(graph_contract=True, score_blocks=[513, 257, 257], distinct_scorers=3,
                 mark_functions=1, nodes=6))
for depth in review.DEPTHS:
    logs.append(dict(timing_graph_contract=True, depth=depth, nodes_per_arm=6,
                     score_x=[512, 256, 256], score_y=257, threads=256,
                     same_mark=True, distinct_scorers=3))
    for i in range(14):
        logs.append(dict(depth=depth, timing_round=i, warmup=i < 2, order=list(review.ORDERS[i % 6]),
                         calls=12, native_ms=12., paired_ms=15., carry_ms=13.5))
logs.append(dict(complete=True, records=207, graph_replays=3, timing_rounds=56,
                 timed_full_array_comparisons=1008, retired=True, archive_closed=True,
                 model_inference=False))
_, timings = review.log_check(logs)
for row in review.timing_results(timings):
    assert row['comparisons']['carry_vs_paired']['latency_delta_percent'] < 0
    assert row['comparisons']['carry_vs_native']['latency_delta_percent'] > 0
# A benefit versus paired must not be misreported as a benefit versus native.
mutations = [(39, 'nodes', 4), (39, 'distinct_scorers', 2), (40, 'same_mark', False),
             (40, 'score_x', [512, 256, 512]), (41, 'calls', 1), (41, 'order', [0, 1, 1]),
             (41, 'carry_ms', float('nan')), (41, 'warmup', False), (41, 'depth', 4096),
             (41, 'paired_ms', 0.), (100, 'records', 206), (100, 'retired', False),
             (100, 'timed_full_array_comparisons', 504)]
for index, field, value in mutations:
    changed = copy.deepcopy(logs)
    changed[index][field] = value
    reject('log/' + field, lambda: review.log_check(changed))
reject('missing 256K timings', lambda: review.timing_results([v for v in timings if v['depth'] != 262144]))
print(json.dumps(dict(passed=True, GPU_used=False, performance_assessed=False,
                     ownership_cases=len(review.LONG_CASES), balanced_three_arm_orders=True,
                     reference_distinction_checked=True, negative_controls_rejected=rejected)))
