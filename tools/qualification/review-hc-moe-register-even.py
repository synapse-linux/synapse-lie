#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU review of full native/candidate arrays, including changed-input graphs."""
import gzip
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

_path = Path(__file__).with_name('review-hc-moe-next.py')
_spec = importlib.util.spec_from_file_location('hc_moe_numeric_review', _path)
numeric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(numeric)
ROWS = numeric.ROWS + [2048] * 3


def protocol(records, *, timing_field='register_even', invalid_bindings=26):
    assert records[-1] == dict(passed=True, cases=12, array_pairs=96,
                              negative_controls=96, model_inference=False)
    events = [r for r in records if 'case' in r]
    assert [r['case'] for r in events] == list(range(8)) + [9, 10, 11, 8]
    cases = {r['case']: r for r in events}
    for i, case in cases.items():
        assert case['rows'] == ROWS[i] and case['seed'] == 139 + i * 617
        assert case['used'] == (1 if i == 0 else 32 if i == 1 else 10)
        assert case['zero'] == (i == 2)
        assert case['continuations'] == 2 and case['array_pairs'] == 8
        assert case['gate_stride'] == 513
        assert case['exact'] is True
        assert case.get('graph_fixture', False) == (i >= 9)
    assert [r for r in records if 'invalid_bindings_refused' in r] == [
        {'invalid_bindings_refused': invalid_bindings}]
    assert [r for r in records if 'graph_variant' in r] == [
        {'graph_variant': i, 'kernel_nodes': 1} for i in range(2)]
    assert [r for r in records if 'graph_replay' in r] == [
        {'graph_replay': i, 'complete_arrays_exact': True,
         'changed_inputs': True, 'continuations': 2} for i in range(3)]
    assert [r for r in records if 'timed_output_round' in r] == [
        {'timed_output_round': i, 'complete_arrays_exact': True,
         'matches_saved_continuation': True} for i in range(8)]
    timing = []
    for record in records:
        if 'timing_round' not in record:
            continue
        assert set(record) == {'timing_round', 'warmup', timing_field,
                               'calls', 'milliseconds'}
        assert type(record[timing_field]) is bool
        row = dict(record)
        row['fused'] = row.pop(timing_field)
        timing.append(row)
    return cases, numeric.timing(timing)


def check(root, expected, *, protocol_reader=protocol,
          scope='Selected fused HC MoE next-injection versus register-even delivery'):
    root = Path(root)
    assert hashlib.sha256((root / 'plan.json').read_bytes()).hexdigest() == expected
    records = [json.loads(line) for line in (root / 'fixture.jsonl').read_text().splitlines()]
    cases, times = protocol_reader(records)
    witnesses, seen, saved = [], set(), {}
    with gzip.open(root / 'arrays.bin.gz', 'rb') as stream:
        while header := stream.read(40):
            assert len(header) == 40
            test, n, slot, width, count = struct.unpack('<5Q', header)
            assert test in cases and n == ROWS[test] and slot < 8
            assert (test, slot) not in seen
            seen.add((test, slot))
            active = n * [numeric.D, 4, numeric.D, 12][slot % 4]
            assert width == [4, 4, 2, 4][slot % 4] and count == active + 32
            a, b = bytearray(), bytearray()
            for offset in range(0, count * width, 16384):
                size = min(16384, count * width - offset)
                x, y = stream.read(size), stream.read(size)
                assert len(x) == len(y) == size
                a.extend(x)
                b.extend(y)
            values = numeric.exact_pair(a, b, width, active)
            if slot < 4:
                for t in (0, n // 2, n - 1):
                    saved.setdefault((test, t), {})[slot] = list(
                        values[t * (active // n):(t + 1) * (active // n)])
            if slot == 3:
                witnesses.append(numeric.fp64(cases[test], {
                    t: saved.pop((test, t)) for t in (0, n // 2, n - 1)}))
    assert seen == {(test, slot) for test in range(12) for slot in range(8)}
    assert not saved and len(witnesses) == 12
    with (root / 'arrays.bin.gz').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(scope=scope,
                exact_parent_array_pairs=96, fp64_witnesses=witnesses,
                changed_input_graph_replays=3, graph_continuations=2,
                timed_complete_array_checks=32, in_place_injection=True,
                arrays_sha256=digest, model_inference=False,
                default_promoted=False, **times)
