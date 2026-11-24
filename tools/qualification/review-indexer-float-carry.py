#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Three-arm full-array indexer review through 256K; no GPU execution."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


oracle = module('indexer_pair_oracle', 'review-indexer-query-pair.py')
proof = module('indexer_pair_ownership', 'prove-indexer-query-pair.py')
demand = oracle.demand
G = oracle.G
DEPTHS = (8192, 32768, 131072, 262144)
ORDERS = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
LONG_CASES = [
    (129, 262015, 5, 4, 512, 65600, 0), (511, 261633, 0, 4, 512, 65600, 0),
    (512, 261632, 0, 4, 512, 65600, 0), (513, 261631, 0, 4, 512, 65600, 0),
    (17, 262127, 0, 4, 512, 65600, 1), (17, 262127, 0, 4, 512, 65600, 2),
    (17, 262127, 0, 4, 512, 65600, 3), (17, 262127, 0, 4, 512, 65600, 4),
]
CASES = proof.CASES + LONG_CASES


def logical_records():
    records = [('case', tuple(s), 0) for s in CASES]
    for replay, start in enumerate((261631, 257535, 253439)):
        records.append(('graph', (513, start, 0, 4, 512, 65600, 0), replay))
    for depth in DEPTHS:
        refs = []
        for bank in range(3):
            refs.append(len(records))
            records.append(('reference', (512, depth - 512, 0, 4, 512, 65600, 0), bank))
        for _ in range(14):
            for ident in refs:
                records.append(('timed-reference', (512, depth - 512, 0, 4, 512, 65600, 0), ident))
    return records


def validate(h, query, keys, scores, masks):
    demand(len(scores) == len(masks) == 3, 'Three complete arms required')
    # The independent F32 tree and stable full-row top-k check is shared with
    # the retained pair oracle. Every byte of the third arm must also match.
    demand(scores[2] == scores[0] and masks[2] == masks[0], 'Float carry full-array parity')
    return oracle.validate(h, query, keys, scores[0], scores[1], masks[0], masks[1])


def interleaved(stream, count):
    arms = [bytearray() for _ in range(3)]
    for at in range(0, count, 16384):
        size = min(16384, count - at)
        for arm in arms:
            arm.extend(oracle.take(stream, size))
    return arms


def log_check(logs):
    demand(logs[-1] == dict(complete=True, records=207, graph_replays=3,
                           timing_rounds=56, timed_full_array_comparisons=1008,
                           retired=True, archive_closed=True, model_inference=False),
           'Three-arm completion contract')
    graph = [v for v in logs if 'graph_contract' in v]
    demand(graph == [dict(graph_contract=True, score_blocks=[513, 257, 257],
                          distinct_scorers=3, mark_functions=1, nodes=6)], 'Actual three-arm graph')
    timing_graphs = [v for v in logs if 'timing_graph_contract' in v]
    demand(timing_graphs == [dict(timing_graph_contract=True, depth=depth,
                                 nodes_per_arm=6, score_x=[512, 256, 256], score_y=257,
                                 threads=256, same_mark=True, distinct_scorers=3)
                             for depth in DEPTHS], 'Actual timing selection')
    records = [v for v in logs if 'record' in v]
    demand(len(records) == 39, 'Full three-arm record count')
    for v in records:
        demand(v['exact'] and v['guards'] and v['immutable'], 'Incomplete full arrays')
    timings = [v for v in logs if 'timing_round' in v]
    demand(len(timings) == 56 and len(logs) == 101, 'Three-arm transcript count')
    for index, timing in enumerate(timings):
        round_id = index % 14
        demand((timing['depth'], timing['timing_round'], timing['warmup'],
                timing['order'], timing['calls']) ==
               (DEPTHS[index // 14], round_id, round_id < 2, list(ORDERS[round_id % 6]), 12),
               'Frozen balanced arm order')
        demand(all(math.isfinite(timing[k]) and timing[k] > 0
                   for k in ('native_ms', 'paired_ms', 'carry_ms')), 'Invalid event timing')
    return records, timings


def timing_results(timings):
    results = []
    for depth in DEPTHS:
        rows = [v for v in timings if v['depth'] == depth]
        demand(len(rows) == 14 and [v['timing_round'] for v in rows] == list(range(14)),
               'Complete context timing rounds')
        measured = rows[2:]
        means = {name: sum(v[name + '_ms'] for v in measured) / (12 * 12)
                 for name in ('native', 'paired', 'carry')}
        comparisons = {}
        for control, candidate in (('native', 'paired'), ('paired', 'carry'), ('native', 'carry')):
            comparisons[candidate + '_vs_' + control] = dict(
                latency_delta_percent=(means[candidate] / means[control] - 1) * 100,
                favorable_rounds=sum(v[candidate + '_ms'] < v[control + '_ms'] for v in measured))
        results.append(dict(context=depth, ms_per_complete_score_mark=means,
                            comparisons=comparisons, measured_rounds=12, rounds=rows,
                            model_throughput_claim=False))
    return results


def check(root, expected_sha):
    raw = (root / 'plan.json').read_bytes()
    demand(hashlib.sha256(raw).hexdigest() == expected_sha, 'Frozen plan hash')
    plan = json.loads(raw)
    demand(plan['schema'] == 'synapse-lie.indexer-float-carry-component.v1'
           and plan['cases'] == ['fixture'], 'Frozen float-carry scope')
    demand(plan['numeric_cases'] == [list(s) for s in CASES], 'Exact 24 numerical cases')
    loaded = json.loads((root / 'loaded-codeobjects.json').read_text())
    demand(loaded['passed'] and len(loaded['targets']) == 3, 'Three loaded images required')
    demand({x['name'] for x in loaded['targets']} == {'parent', 'candidate', 'carry'}, 'Image roles')
    images = {}
    for role in ('parent', 'candidate', 'carry'):
        target = next(x for x in loaded['targets'] if x['name'] == role)
        expected = (root / ('expected-' + role + '.hsaco')).read_bytes()
        storage = (root / ('loaded-' + role + '-storage.hsaco')).read_bytes()
        demand(64 <= len(expected) == target['expected_prefix_bytes'] and
               len(storage) == target['loaded_storage_bytes'] and storage[:len(expected)] == expected,
               'Actual loaded image mismatch: ' + role)
        images[role] = dict(expected_sha256=hashlib.sha256(expected).hexdigest(),
                            loaded_storage_sha256=hashlib.sha256(storage).hexdigest(),
                            loaded_storage_bytes=len(storage))
    demand(len({v['expected_sha256'] for v in images.values()}) == 3, 'Aliased image roles')
    demand(json.loads((root / 'fixture-exit.json').read_text())['actual_exit_code'] == 0, 'Fixture exit')
    logs = [json.loads(v) for v in (root / 'fixture.jsonl').read_text().splitlines()]
    record_logs, timings = log_check(logs)
    expected_records = logical_records()
    demand(len(expected_records) == 207, 'Expected logical record count')
    refs = {}
    numeric = timed = ranked = witnesses = compared = log_index = mask_rows = 0
    error = 0.
    with gzip.open(root / 'arrays.bin.gz', 'rb') as stream:
        demand(oracle.take(stream, 8) == b'LIEIXP02', 'Three-arm archive identity')
        for ident, (kind, spec, ref) in enumerate(expected_records):
            size = struct.unpack('<Q', oracle.take(stream, 8))[0]
            demand(0 < size <= 4096, 'Header bound')
            header = json.loads(oracle.take(stream, size))
            n, start, first, ratio, budget, blocks, pattern = spec
            words = (blocks + 31) // 32
            want = dict(record=ident, kind=kind, reference=ref, rows=n, start=start, first=first,
                        ratio=ratio, budget=budget, blocks=blocks, words=words, pattern=pattern,
                        query_count=n * 512 + 2 * G, key_count=blocks * 128 + 2 * G,
                        score_count=n * blocks + 2 * G, mask_count=n * words + 2 * G)
            demand(header == want, 'Logical record header/order')
            if kind == 'timed-reference':
                demand(ref in refs and refs[ref]['rows'] == n and refs[ref]['start'] == start,
                       'Timed full-array reference binding')
                timed += 6
                continue
            query = oracle.take(stream, header['query_count'] * 4)
            keys = oracle.take(stream, header['key_count'] * 2)
            scores = interleaved(stream, header['score_count'] * 4)
            masks = interleaved(stream, header['mask_count'] * 4)
            result = validate(header, query, keys, scores, masks)
            numeric += 1
            ranked += result['ranked_live_scores']
            witnesses += result['F32_FP64_witnesses']
            error = max(error, result['FP64_max_abs'])
            compared += 2 * (len(scores[0]) + len(masks[0]))
            mask_rows += n
            demand(record_logs[log_index] == dict(record=ident, kind=kind, rows=n,
                                                  exact=True, guards=True, immutable=True),
                   'Array/transcript binding')
            log_index += 1
            if kind == 'reference':
                refs[ident] = dict(rows=n, start=start,
                                  score_sha256=hashlib.sha256(scores[0]).hexdigest(),
                                  mask_sha256=hashlib.sha256(masks[0]).hexdigest())
        demand(not stream.read(1), 'Trailing archive bytes')
    demand(numeric == 39 and timed == 1008 and len(refs) == 12, 'Complete three-arm numerical coverage')
    return dict(passed=True, exact_score_mask_bits=True, encoded_operand_records=numeric,
                full_array_comparisons=numeric * 4, timed_full_array_comparisons=timed,
                timed_lossless_reference_records=168, mask_rows_checked=mask_rows,
                ranked_live_scores=ranked, F32_FP64_witnesses=witnesses, FP64_max_abs=error,
                compared_candidate_bytes=compared, loaded_codeobjects=images,
                references={str(k): v for k, v in refs.items()}, timing=timing_results(timings),
                model_inference=False, quality_assessed=False)
