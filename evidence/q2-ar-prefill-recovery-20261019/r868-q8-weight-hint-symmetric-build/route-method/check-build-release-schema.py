# SPDX-License-Identifier: MIT
"""Test the host release schema with the actual collected R868 receipts."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixed = load('actual_corrected_binding', HERE / 'bind-build.py')
old = load('actual_failed_binding', HERE / 'actual-binding-first/bind-build.py')
plan = fixed.read(BUILD / 'masked-build-plan.json')
root = BUILD / plan['label']
strong, release = fixed.read(root / 'strong-closure.json'), fixed.read(root / 'release.json')
digest = fixed.sha(BUILD / 'masked-build-plan.json')
assert 'label' not in release
try:
    old.intake(BUILD)
except KeyError as error:
    assert error.args == ('label',)
else:
    raise AssertionError('Original missing-label failure was not reproduced')
fixed.release_contract(plan, strong, release, digest)
refused = []


def reject(name, p=plan, s=strong, r=release, want=digest):
    try:
        fixed.release_contract(p, s, r, want)
    except (AssertionError, KeyError):
        refused.append(name)
    else:
        raise AssertionError('Invalid actual-receipt mutation accepted: ' + name)


for name, key, value in [('plan_hash', 'plan_sha256', '0' * 64),
                         ('lease_policy', 'lease_policy', 'wrong-owner-policy'),
                         ('future_grant', 'future_grant', True), ('failed_release', 'passed', False),
                         ('wrong_timestamp_type', 'released_at', 0), ('foreign_schema_label', 'label', 'other')]:
    row = copy.deepcopy(release)
    row[key] = value
    reject(name, r=row)
row = copy.deepcopy(release)
del row['future_grant']
reject('missing_future_grant', r=row)
row = copy.deepcopy(strong)
row['label'] = 'other-window'
reject('strong_wrong_window', s=row)
row = copy.deepcopy(strong)
row['plan_sha256'] = '0' * 64
reject('strong_wrong_plan', s=row)
row = copy.deepcopy(plan)
row['label'] = 'other-window'
reject('plan_wrong_window', p=row)
reject('wrong_required_plan', want='0' * 64)


def body(path, name):
    text = path.read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


assert body(HERE / 'bind-build.py', 'proof_contract') == body(
    HERE / 'actual-binding-first/bind-build.py', 'proof_contract')
result = dict(passed=True, CPU_only=True, actual_original_failure_reproduced=True,
              actual_collected_release_accepted=True, host_link_proof_contract_unchanged=True,
              negative_controls=refused, build_plan_sha256=digest,
              actual_release_sha256=fixed.sha(root / 'release.json'),
              source_sha256={str(p.relative_to(HERE)): fixed.sha(p) for p in
                             [Path(__file__), HERE / 'bind-build.py', HERE / 'actual-binding-first/bind-build.py']},
              remote_calls=0, GPU_used=False, model_request=False, future_grant=False)
with (HERE / 'actual-release-schema-checks.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
print(json.dumps(result))
