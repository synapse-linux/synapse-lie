# SPDX-License-Identifier: MIT
"""Discriminating checks of the exact word qualifier transcript and composition."""
import copy
import importlib.util
import io
import json
from pathlib import Path


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


review = load('word_review', 'review-indexer-word.py')
composer = load('word_gpu_compose', 'indexer-word-gpu-compose.py')
rejected = []


def reject(label, function):
    try:
        function()
    except (ValueError, KeyError, IndexError):
        rejected.append(label)
    else:
        raise AssertionError('Accepted defect: '+label)


source = Path(__file__).with_name('indexer-query-pair-gpu.cpp').read_bytes()
generated, receipt = composer.compose(source)
assert receipt['inverse_exact'] and receipt['numerical_generation_and_guard_archive_bodies_exact']
assert b'unsigned arm=(round+order)%2;' in generated
assert b'"LIEIXW01"' in generated
reject('changed parent fixture', lambda: composer.compose(source+b'\n'))
records = review.carry.logical_records()
assert len(records) == 207 and sum(k != 'timed-reference' for k, _, _ in records) == 39
logs = [dict(record=i, kind=kind, rows=s[0], exact=True, guards=True, immutable=True)
    for i, (kind, s, _) in enumerate(records) if kind != 'timed-reference']
logs.append(copy.deepcopy(review.GRAPH))
for depth in review.DEPTHS:
    logs.append(review.timing_graph(depth))
    for i in range(14):
        logs.append(dict(depth=depth, timing_round=i, warmup=i < 2, first=i % 2,
            calls=12, control_ms=12., candidate_ms=12.1 if i % 2 else 11.9))
logs.append(copy.deepcopy(review.LAUNCHES))
logs.append(copy.deepcopy(review.COMPLETE))
_, timings = review.log_check(logs)
for row in review.timing_results(timings):
    assert row['measured_pairs'] == 12 and len(row['all_pairs']) == 14
    assert row['by_order'][0]['latency_delta_percent'] < 0 < row['by_order'][1]['latency_delta_percent']
for index, row in enumerate(logs):
    for field, value in row.items():
        if type(value) is bool:
            mutated = not value
        elif type(value) is int:
            mutated = value+1
        elif type(value) is float:
            mutated = float('nan')
        elif isinstance(value, list):
            mutated = [value[0]+1, *value[1:]]
        else:
            continue
        broken = copy.deepcopy(logs)
        broken[index][field] = mutated
        # Record IDs/shape/order are checked against archive headers by check(),
        # not by the earlier transcript-only stage.
        if 'record' in row and field in ('record', 'rows'):
            continue
        reject(f'transcript/{index}/{field}', lambda: review.log_check(broken))
reject('extra log record', lambda: review.log_check(logs+[{}]))
reject('missing log record', lambda: review.log_check(logs[:-1]))
reject('missing long-context timings', lambda: review.timing_results(
    [v for v in timings if v['depth'] != 262144]))
size = 16384+31
arms = (bytes([17])*size, bytes([29])*size)
raw = b''.join(a[i:i+16384] for i in range(0, size, 16384) for a in arms)
assert review.oracle.paired(io.BytesIO(raw), size) == arms
reject('truncated second archive arm', lambda: review.oracle.paired(io.BytesIO(raw[:-1]), size))
print(json.dumps(dict(passed=True, GPU_used=False, composition=receipt,
    full_array_numeric_oracle='unchanged review-indexer-query-pair.py::validate',
    balanced_order_strata_discriminated=True, negative_controls_rejected=len(rejected))))
