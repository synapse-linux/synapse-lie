# SPDX-License-Identifier: MIT
"""Prepare CPU-testable build coordination; never freeze admission or stage."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
OLD = H.parent / 'r790-mtp-matrix-views-normal-build-r2'
PACKAGE = H.parent / 'r800-q8-generic-cu-build-preparation/package-r2'
LABEL = 'lie-q8-generic-cu-build-20261106-r801'


def write_new(path, raw):
    with path.open('xb') as output:
        output.write(raw)


source = (OLD / 'build-controller.py').read_text()
old_label = 'lie-mtp-matrix-views-normal-build-20261106-r790'
source = source.replace(old_label, LABEL)
source = source.replace('synapse-lie.mtp-matrix-views-normal-build.v1', 'synapse-lie.q8-generic-cu-build.v1')
assert source.count('build_seconds=1800, review_seconds=300, whole_seconds=2400') == 1
source = source.replace('build_seconds=1800, review_seconds=300, whole_seconds=2400',
                         'build_seconds=2700, review_seconds=600, whole_seconds=3600')
contract = json.loads((PACKAGE / 'package-inputs/build-contract.json').read_bytes())
pins = list(contract['installed_pins'])
ctest = json.loads((H / 'ctest-read-only-custody.json').read_bytes())
assert ctest['actual_exit_code'] == 0 and ctest['observed']['read_only'] and not ctest['observed']['new_GPU_work']
row = ctest['observed']; pins.append({k: row[k] for k in ['path', 'bytes', 'sha256']})
installed = sorted(p['path'] for p in pins)
tree = ast.parse(source)
node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
    isinstance(v, ast.Name) and v.id == 'INSTALLED' for v in n.targets))
start, end = node.col_offset, node.end_col_offset
assert node.lineno == node.end_lineno
lines = source.splitlines(keepends=True)
lines[node.lineno - 1] = lines[node.lineno - 1][:start] + 'INSTALLED = ' + repr(installed) + lines[node.lineno - 1][end:]
source = ''.join(lines)
write_new(H / 'build-controller.py', source.encode())
for name in ['build-case.py', 'owned-build-helpers.py', 'helper-preservation.json', 'launch-build.py']:
    write_new(H / name, (OLD / name).read_bytes())
external = (OLD / 'external-build-check.py').read_text()
assert external.count(old_label) == 1
write_new(H / 'external-build-check.py', external.replace(old_label, LABEL).encode())

# A validation fixture deliberately retains an old closed predecessor; it is
# NOT an admission plan and cannot match the live R792-admitted registry tail.
fixture = json.loads((OLD / 'masked-build-plan.json').read_bytes())
fixture.update(label=LABEL, schema='synapse-lie.q8-generic-cu-build.v1',
    build_seconds=2700, review_seconds=600, whole_seconds=3600, installed_files=pins,
    authorization='CPU validation fixture only; not a frozen admission plan or GPU grant.')
for name in ['build-controller.py', 'build-case.py', 'owned-build-helpers.py', 'build-review.py']:
    fixture['staged_sha256'][name] = hashlib.sha256((H / name).read_bytes()).hexdigest()
    fixture['staged_sizes'][name] = (H / name).stat().st_size
for name in ['workspace.tar.gz', 'workspace-inputs.json']:
    fixture['staged_sha256'][name] = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
    fixture['staged_sizes'][name] = (PACKAGE / name).stat().st_size
    fixture['local_inputs'][name] = str((PACKAGE / name).relative_to(ROOT))
for name in ['build-controller.py', 'build-case.py', 'owned-build-helpers.py', 'build-review.py']:
    fixture['local_inputs'][name] = str((H / name).relative_to(ROOT))
fixture['runner_source_sha256'] = fixture['staged_sha256']['build-controller.py']
fixture['test_fixture_only_not_admission'] = True
write_new(H / 'validation-fixture.json', (json.dumps(fixture, indent=2) + '\n').encode())

old_tree = ast.parse((OLD / 'build-controller.py').read_text())
new_tree = ast.parse(source)
old_helper = next(n.value.value for n in old_tree.body if isinstance(n, ast.Assign) and any(
    isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets))
new_helper = next(n.value.value for n in new_tree.body if isinstance(n, ast.Assign) and any(
    isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets))
assert old_helper == new_helper == (H / 'owned-build-helpers.py').read_text()
unchanged = []
for name in ['helpers', 'stage', 'main']:
    before = next(n for n in old_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    after = next(n for n in new_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert ast.dump(before, include_attributes=False) == ast.dump(after, include_attributes=False), name
    unchanged.append(name)
report = dict(passed=True, exact_reused_lifecycle_helper_source=True,
    unchanged_controller_function_AST=unchanged,
    exact_reused_case_and_launcher=True, external_verifier_change='Label only',
    build_review_replaced_for_actual_Q8_artifacts=True, installed_SDK_tool_files=len(installed),
    package_sha256=fixture['staged_sha256']['workspace.tar.gz'],
    fixture_only=True, actual_admission_plan_frozen=False, remote_stage=False,
    GPU_used=False, future_grant=False)
write_new(H / 'method-preparation.json', (json.dumps(report, indent=2) + '\n').encode())
print(json.dumps(report))
