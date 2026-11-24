# SPDX-License-Identifier: MIT
"""Frozen complete Q8 arrays/FP64/actual graph/images/timing review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(root, wanted):
    assert sha(root / 'plan.json') == wanted
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['schema'] == 'synapse-lie.q8-weight-cache-hint-window.v1'
    assert plan['cases'] == ['numerical'] and not plan['model_inference']
    for name, digest in plan['staged_sha256'].items():
        assert sha(root / name) == digest, name
    case = root / 'numerical'
    child_raw = (json.dumps(plan['child_plans']['numerical'], sort_keys=True, indent=2) + '\n').encode()
    assert (case / 'plan.json').read_bytes() == child_raw
    child_sha = hashlib.sha256(child_raw).hexdigest()
    assert child_sha == plan['child_plan_sha256']['numerical']
    exit_status = json.loads((case / 'fixture-exit.json').read_text())
    assert exit_status['actual_exit_code'] == 0 and not exit_status['timed_out']
    spec = importlib.util.spec_from_file_location('frozen_subwave_reader', root / 'review-q8-weight-cache-hint.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    result = reader.check(case, child_sha)
    assert result['passed'] and result['full_output_pairs'] == 103
    assert result['fp64_witnesses'] == 76 and result['timed_complete_arrays'] == 168
    return dict(passed=True, plan_sha256=wanted, actual_GPU_launch_proven=True,
        case_results=dict(numerical=result), full_output_pairs=103,
        model_inference=False, quality_assessed=False, operator_performance_assessed=True,
        model_performance_assessed=False, normal_default_changed=False)


if __name__ == '__main__':
    root, wanted = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=wanted)
    try:
        result.update(check(root, wanted))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
