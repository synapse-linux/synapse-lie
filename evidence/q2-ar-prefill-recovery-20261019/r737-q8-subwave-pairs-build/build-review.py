# SPDX-License-Identifier: MIT
"""Independent input/CTest/whole-image/ISA replay of the private masked build."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(root):
    plan = json.loads((root / 'plan.json').read_text())
    workspace = root / 'workspace'
    assert plan['GPU_masked'] and not plan['model_inference']
    status = json.loads((root / 'build-case-result.json').read_text())
    assert status['actual_exit_code'] == 0 and not status['timed_out']
    inventory = json.loads((root / 'workspace-inputs.json').read_text())
    for name, pin in inventory.items():
        assert (workspace / name).stat().st_size == pin['bytes'] and sha(workspace / name) == pin['sha256'], name
    receipt = json.loads((workspace / 'build-receipt.json').read_text())
    commands = json.loads((workspace / 'commands.json').read_text())
    assert len(commands) == 3 and all(row['actual_exit_code'] == 0 for row in commands)
    assert commands[2]['argv'] == ['/usr/bin/ctest', '--test-dir', str(workspace / 'build'), '--output-on-failure']
    assert re.search(r'100% tests passed, 0 tests failed out of\s+5\b', (workspace / 'command-2.stdout').read_text())
    assert receipt['passed'] and receipt['actual_CTests'] == 5
    assert sha(workspace / 'candidate.o') == receipt['candidate_object_sha256']
    spec = importlib.util.spec_from_file_location('independent_q8_audit', workspace / 'audit-object.py')
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    actual = auditor.audit(workspace, root / 'independent-numerical-images')
    assert actual == receipt['static_audit']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
        model_inference=False, original_inputs_verified=len(inventory), actual_CTests=5,
        actual_complete_ISA_reverified=True, selected_parent_image_exact=True,
        objects=actual['objects'], actual_GPU_numerics=False, performance_assessed=False,
        future_grant=False)


root = Path(sys.argv[1])
result = dict(passed=False, GPU_used=False, plan_sha256=sha(root / 'plan.json'))
try:
    result.update(check(root))
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
(root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
raise SystemExit(0 if result['passed'] else 1)
