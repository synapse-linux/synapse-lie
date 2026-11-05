# SPDX-License-Identifier: MIT
"""Exact original array oracle; explicit 32-thread/two-image qualification scope."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location('q8_subwave_original_reader',
    Path(__file__).with_name('review-q8-k-row-pairs.py'))
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
SCHEMA = 'synapse-lie.q8-subwave-pairs-component.v1'


def graph_contract(logs, symbols):
    # Validate actual geometry before adapting only the lane-count field to the
    # existing complete pointer/grid/dependency checker. Never rewrite evidence.
    projected = copy.deepcopy(logs)
    for node in projected:
        if 'graph_node' in node and node['arm'] == 1:
            assert node['block'] == [32, 1, 1]
            node['block'] = [64, 1, 1]
    result = original.graph_contract(projected, symbols, 64, 2)
    result.pop('threads')
    return dict(**result, native_threads=64, candidate_threads=32,
                actual_geometry_checked_before_projection=True)


def loaded(root, plan):
    report = json.loads((root / 'loaded-codeobjects.json').read_text())
    assert report['passed'] is True
    assert type(report['memory_objects_observed']) is int and report['memory_objects_observed'] >= 2
    assert len(report['targets']) == 2 and {x['name'] for x in report['targets']} == {'parent', 'candidate'}
    assert set(plan['loaded_images']) == {'parent', 'candidate'}
    assert plan['loaded_images']['parent']['sha256'] != plan['loaded_images']['candidate']['sha256']
    result = {}
    for role in ('parent', 'candidate'):
        wanted = plan['loaded_images'][role]
        expected = (root / ('expected-' + role + '.hsaco')).read_bytes()
        actual = (root / ('loaded-' + role + '-storage.hsaco')).read_bytes()
        entry = next(x for x in report['targets'] if x['name'] == role)
        assert len(expected) == wanted['bytes'] == entry['expected_prefix_bytes']
        assert hashlib.sha256(expected).hexdigest() == wanted['sha256']
        assert len(expected) <= len(actual) == entry['loaded_storage_bytes'] <= 64 * 1024**2
        assert actual[:len(expected)] == expected
        result[role] = dict(expected_sha256=wanted['sha256'],
            actual_storage_sha256=hashlib.sha256(actual).hexdigest(), actual_storage_bytes=len(actual))
    return result


def check(root, wanted):
    root = Path(root)
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == wanted
    plan = json.loads(raw)
    assert plan['schema'] == SCHEMA
    assert 'mul_mat_vec_q8_subwave_pairs' in plan['graph_symbols']['candidate']
    assert 'mul_mat_vec_q8_k_cooperative' in plan['graph_symbols']['native']
    for name, digest in plan['staged_sha256'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    assert json.loads((root / 'fixture-exit.json').read_text())['actual_exit_code'] == 0
    logs = [json.loads(line) for line in (root / 'fixture.stdout.jsonl').read_text().splitlines()]
    assert len(logs) == 79
    assert all(any(k in row for k in ('case', 'graph_bank', 'graph_node', 'graph_edge', 'timing_round', 'complete')) for row in logs)
    assert logs[-1] == dict(complete=True, cases=13, records=103, graph_replays=3,
        refusals=21, timed_complete_arrays=168, closed=True, archive_closed=True, model_inference=False)
    cases = [row for row in logs if 'case' in row]
    assert len(cases) == 13
    for index, row in enumerate(cases):
        assert set(row) == {'case', 'm', 'changed_graph', 'fp64_max_abs'}
        assert row['case'] == index and row['m'] == ([16384] * 5 + [13312] * 5 + [16384] * 3)[index]
        assert row['changed_graph'] == (index >= 10)
        assert type(row['fp64_max_abs']) in (int, float) and math.isfinite(row['fp64_max_abs']) and row['fp64_max_abs'] >= 0
    result = original.arrays(root / 'arrays.bin.gz')
    timing = original.timing(logs, conditioned=True)
    for values in timing.values():
        values['candidate_ms_per_call'] = values.pop('paired_ms_per_call')
        for pair in values['all_pairs']:
            pair['candidate_ms'] = pair.pop('paired_ms')
    return dict(**result, passed=True, graph_contract=graph_contract(logs, plan['graph_symbols']),
        timing=timing, loaded_codeobjects=loaded(root, plan), model_inference=False, quality_assessed=False)


if __name__ == '__main__':
    import sys
    import traceback
    root, wanted = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=wanted)
    try:
        result.update(check(root, wanted))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
