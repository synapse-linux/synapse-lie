# SPDX-License-Identifier: MIT
"""Frozen entry point for complete saved HC-up fixture qualification."""
import hashlib
import json
import math
from pathlib import Path

import hc_up_subwave_arrays as reader


def check(root, want):
    root = Path(root)
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == want
    plan = json.loads(raw)
    assert plan['schema'] == 'synapse-lie.hc-up-subwave-component.v1'
    assert plan['model_inference'] is False and plan['normal_default_changed'] is False
    status = json.loads((root / 'fixture-exit.json').read_bytes())
    assert status['actual_exit_code'] == 0 and status['timed_out'] is False
    events = [json.loads(line) for line in (root / 'fixture.stdout.jsonl').read_text().splitlines()]
    assert len(events) == 137
    tags = ('case', 'graph_bank', 'graph_node', 'graph_edge', 'timing_round', 'complete')
    assert all(sum(tag in row for tag in tags) == 1 for row in events)
    assert events[-1] == dict(synthetic=True, model_inference=False, complete=True,
        cases=23, records=263, graph_replays=3, timed_complete_arrays=1344,
        refusals=54, one_bit_detector=True, closed=True, archive_closed=True)
    cases = [row for row in events if 'case' in row]
    assert len(cases) == 23
    for ident, (row, spec) in enumerate(zip(cases, reader.expected_headers()[:23], strict=True)):
        _, _, pattern, origin, injected, witness = spec
        assert set(row) == {'case', 'pattern', 'origin', 'injected', 'witness', 'changed_graph', 'fp64_max_abs'}
        assert (row['case'], row['pattern'], row['origin']) == (ident, pattern, origin)
        assert row['injected'] is bool(injected) and row['witness'] is bool(witness)
        assert row['changed_graph'] is (ident >= 20)
        assert type(row['fp64_max_abs']) in (int, float) and math.isfinite(row['fp64_max_abs']) and row['fp64_max_abs'] >= 0
    result = reader.scan_archive(root / 'arrays.bin.gz')
    result.update(graph_contract=reader.graph_contract(events, plan['graph_symbols']),
        timing=reader.timing_contract(events),
        loaded_codeobjects=reader.loaded_images(root, plan['loaded_images']),
        actual_GPU_launch_proven=True, operator_performance_assessed=True,
        model_performance_assessed=False, quality_assessed=False,
        normal_default_changed=False, all_slow_samples_retained=True)
    return result
