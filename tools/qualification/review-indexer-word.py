#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent full-array word-mask review; unchanged score/rank numeric oracle."""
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


carry = module('word_existing_carry_coverage', 'review-indexer-float-carry.py')
oracle = carry.oracle
demand = oracle.demand
DEPTHS, CASES = carry.DEPTHS, carry.CASES
IMAGES = {
    'parent': '19325b76c206ec577a33f5c100a8c581b86f10d9fc67448b1464f3e3f8ec03c8',
    'candidate': 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3',
    'carry': '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527',
}
GRAPH = dict(graph_contract=True, score_blocks=[129, 129], distinct_scorers=1,
             mark_functions=2, nodes=4, bound_arguments=True, linear_dependencies=True)
LAUNCHES = dict(launch_binding_contract=True, control_chains=49, candidate_chains=49,
    forwarded_calls=196, suppressed_native_calls=49, identity_discoveries=3, refusals=0, sealed=True)
COMPLETE = dict(complete=True, records=207, graph_replays=3, timing_rounds=56,
    timed_full_array_comparisons=672, retired=True, archive_closed=True, model_inference=False)


def timing_graph(depth):
    return dict(timing_graph_contract=True, depth=depth, nodes_per_arm=6,
        score_x=[128, 128], score_y=257, threads=256, same_scorer=True,
        distinct_marks=2, bound_arguments=True, linear_dependencies=True)


def log_check(logs):
    demand(logs and logs[-1] == COMPLETE, 'Complete word qualifier result')
    demand([v for v in logs if 'graph_contract' in v] == [GRAPH], 'Exact bound graph nodes')
    demand([v for v in logs if 'launch_binding_contract' in v] == [LAUNCHES], 'Actual two-launch owner ledger')
    demand([v for v in logs if 'timing_graph_contract' in v] ==
        [timing_graph(d) for d in DEPTHS], 'Actual timing graph identities and operands')
    records = [v for v in logs if 'record' in v]
    demand(len(records) == 39, 'Complete full-array records')
    for row in records:
        demand(row.get('exact') is True and row.get('guards') is True and
               row.get('immutable') is True, 'Incomplete full array')
    timings = [v for v in logs if 'timing_round' in v]
    demand(len(timings) == 56 and len(logs) == 102, 'Exact transcript count')
    for index, row in enumerate(timings):
        round_id = index % 14
        demand(set(row) == {'depth', 'timing_round', 'warmup', 'first', 'calls',
                           'control_ms', 'candidate_ms'}, 'Timing fields')
        demand((row['depth'], row['timing_round'], row['warmup'], row['first'], row['calls']) ==
            (DEPTHS[index//14], round_id, round_id < 2, round_id % 2, 12), 'Balanced complete-chain order')
        demand(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] > 0
            for k in ('control_ms', 'candidate_ms')), 'Invalid event time')
    return records, timings


def timing_results(timings):
    result = []
    for depth in DEPTHS:
        rows = [v for v in timings if v['depth'] == depth]
        measured = rows[2:]
        demand(len(rows) == 14 and len(measured) == 12, 'Complete measured/warmup timing')
        control = sum(v['control_ms'] for v in measured)/(12*12)
        candidate = sum(v['candidate_ms'] for v in measured)/(12*12)
        orders = []
        for first in (0, 1):
            ordered = [v for v in measured if v['first'] == first]
            demand(len(ordered) == 6, 'Balanced six samples per order')
            a = sum(v['control_ms'] for v in ordered)/(6*12)
            b = sum(v['candidate_ms'] for v in ordered)/(6*12)
            orders.append(dict(first=first, control_ms_per_operator=a,
                candidate_ms_per_operator=b, latency_delta_percent=(b/a-1)*100))
        result.append(dict(context=depth, control_ms_per_operator=control,
            candidate_ms_per_operator=candidate, latency_delta_percent=(candidate/control-1)*100,
            favorable_pairs=sum(v['candidate_ms'] < v['control_ms'] for v in measured),
            measured_pairs=12, warmup_pairs=2, by_order=orders, all_pairs=rows,
            score_and_mark_included=True, model_throughput_claim=False))
    return result


def loaded_images(root):
    loaded = json.loads((root/'loaded-codeobjects.json').read_bytes())
    demand(loaded['passed'] is True and len(loaded['targets']) == 3 and
           {v['name'] for v in loaded['targets']} == set(IMAGES), 'Three exact loaded roles')
    images = {}
    for role, digest in IMAGES.items():
        target = next(v for v in loaded['targets'] if v['name'] == role)
        expected = (root/('expected-'+role+'.hsaco')).read_bytes()
        storage = (root/('loaded-'+role+'-storage.hsaco')).read_bytes()
        demand(hashlib.sha256(expected).hexdigest() == digest, 'Wrong frozen complete image: '+role)
        demand(64 <= len(expected) == target['expected_prefix_bytes'] and
            len(storage) == target['loaded_storage_bytes'] and storage[:len(expected)] == expected,
            'Actual loaded code differs: '+role)
        images[role] = dict(expected_sha256=digest,
            loaded_storage_sha256=hashlib.sha256(storage).hexdigest(), loaded_bytes=len(storage))
    return images


def check(root, expected_sha):
    raw = (root/'plan.json').read_bytes()
    demand(hashlib.sha256(raw).hexdigest() == expected_sha, 'Frozen plan hash')
    plan = json.loads(raw)
    demand(plan['schema'] == 'synapse-lie.indexer-word-component.v1' and
        plan['cases'] == ['fixture'] and plan['numeric_cases'] == [list(s) for s in CASES] and
        plan['expected_images'] == IMAGES, 'Exact frozen numerical and image scope')
    images = loaded_images(root)
    demand(json.loads((root/'fixture-exit.json').read_bytes())['actual_exit_code'] == 0, 'Actual fixture exit')
    logs = [json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
    records, timings = log_check(logs)
    expected = carry.logical_records()
    demand(len(expected) == 207, 'Expected logical record count')
    refs = {}
    numeric = timed = ranked = witnesses = compared = mask_rows = log_index = 0
    error = 0.
    with gzip.open(root/'arrays.bin.gz', 'rb') as stream:
        demand(oracle.take(stream, 8) == b'LIEIXW01', 'Word-mask archive identity')
        for ident, (kind, spec, ref) in enumerate(expected):
            size = struct.unpack('<Q', oracle.take(stream, 8))[0]
            demand(0 < size <= 4096, 'Header bound')
            h = json.loads(oracle.take(stream, size))
            n, start, first, ratio, budget, blocks, pattern = spec
            words = (blocks+31)//32
            want = dict(record=ident, kind=kind, reference=ref, rows=n, start=start, first=first,
                ratio=ratio, budget=budget, blocks=blocks, words=words, pattern=pattern,
                query_count=n*512+32, key_count=blocks*128+32,
                score_count=n*blocks+32, mask_count=n*words+32)
            demand(h == want, 'Logical full-array header/order')
            if kind == 'timed-reference':
                demand(ref in refs and refs[ref]['rows'] == n and refs[ref]['start'] == start,
                       'Timed full-output reference binding')
                timed += 4
                continue
            q = oracle.take(stream, h['query_count']*4)
            k = oracle.take(stream, h['key_count']*2)
            sa, sb = oracle.paired(stream, h['score_count']*4)
            ma, mb = oracle.paired(stream, h['mask_count']*4)
            verdict = oracle.validate(h, q, k, sa, sb, ma, mb)
            numeric += 1
            ranked += verdict['ranked_live_scores']
            witnesses += verdict['F32_FP64_witnesses']
            error = max(error, verdict['FP64_max_abs'])
            compared += len(sa)+len(ma)
            mask_rows += n
            demand(records[log_index] == dict(record=ident, kind=kind, rows=n,
                exact=True, guards=True, immutable=True), 'Array/transcript binding')
            log_index += 1
            if kind == 'reference':
                refs[ident] = dict(rows=n, start=start,
                    score_sha256=hashlib.sha256(sa).hexdigest(), mask_sha256=hashlib.sha256(ma).hexdigest())
        demand(not stream.read(1), 'Trailing archive bytes')
    demand(numeric == 39 and timed == 672 and len(refs) == 12, 'Complete array coverage')
    return dict(passed=True, exact_score_mask_bits=True, encoded_operand_records=numeric,
        full_array_comparisons=numeric*2, timed_full_array_comparisons=timed,
        timed_lossless_reference_records=168, mask_rows_checked=mask_rows, ranked_live_scores=ranked,
        F32_FP64_witnesses=witnesses, FP64_max_abs=error, compared_candidate_bytes=compared,
        loaded_codeobjects=images, references={str(k): v for k, v in refs.items()},
        timing=timing_results(timings), model_inference=False, quality_assessed=False,
        normal_default_changed=False, future_grant=False)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--plan-sha256', required=True)
    args = ap.parse_args()
    print(json.dumps(check(args.root.resolve(), args.plan_sha256)))
