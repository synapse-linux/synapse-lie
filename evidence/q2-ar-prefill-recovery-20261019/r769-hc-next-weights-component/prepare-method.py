# SPDX-License-Identifier: MIT
"""Bind the unchanged complete HC fixture to the audited R766/R768 pair."""
import ast, copy, hashlib, json
from pathlib import Path
import shutil, subprocess

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
O, B = E / 'r501-hc-moe-issue-fence-component', E / 'r768-hc-next-weights-qualifier-build-r2'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert not (H / 'method-draft.json').exists()
bp = read(B / 'masked-build-plan.json')
assert read(B / 'verification.json')['passed']
w = B / bp['label'] / 'workspace'
b = read(w / 'build-receipt.json')
assert b['passed'] and b['complete_linked_pair_image_exact'] and b['inherited_actual_CTests'] == 10
binary = w / b['binary']['path']
assert sha(binary) == b['binary']['sha256']
for name in ('launch-window.py', 'drive-window.py', 'collect.py', 'core-case.py'):
    shutil.copyfile(O / name, H / name)
review = (O / 'review.py').read_text().replace('synapse-lie.hc-moe-issue-fence.v1',
    'synapse-lie.hc-next-weights.v1').replace('review-hc-moe-issue-fence.py', 'review-hc-next-weights.py')
(H / 'review.py').write_text(review)
local = {n: str((H / n).relative_to(R)) for n in ('core-case.py', 'review.py')}
for n in ('review-hc-next-weights.py', 'review-hc-moe-wave-scale.py',
          'review-hc-moe-register-even.py', 'review-hc-moe-next.py'):
    local[n] = 'tools/qualification/' + n
local['fixture'] = str(binary.relative_to(R))
image = w / 'retained/expected-hc-pair.hsaco'
assert sha(image) == b['static_audit']['image']['sha256']
for role in ('parent', 'candidate'):
    local['expected-' + role + '.hsaco'] = str(image.relative_to(R))
p = copy.deepcopy(read(O / 'window-plan.json'))
for key in ('analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256',
            'predecessor', 'method_checks_sha256', 'live_state_verified_for_new_scope'):
    p.pop(key, None)
for key in ('boot_id', 'registry_path', 'model_assets', 'installed_files'):
    p[key] = bp[key]
p.update(schema='synapse-lie.hc-next-weights.v1', label='lie-hc-next-weights-20261106-r769',
    model_path=bp['model_assets']['qwen']['path'], method_only_draft=True,
    predecessor_pending=bp['label'], predecessor_pending_plan_sha256=sha(B / 'masked-build-plan.json'),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    local_inputs=local, staged_sha256={n: sha(R / path) for n, path in local.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in local.items()},
    build_proof_sha256=sha(w / 'build-receipt.json'), numerical_build_proof_sha256=b['numerical_build_receipt_sha256'],
    function_symbols=b['static_audit']['function_symbols'], expected_image_sha256=sha(image),
    hypothesis='Only original F32 next-injection coefficient load addressing changes to raw b128. Same values, original source arithmetic, issue fences, four barriers, 16 arguments and outputs; no precision narrowing or weight mirror. Full outputs, FP64, guards, changed-input graphs and actual loaded pair image precede timing interpretation.',
    authorization='Standing user authorization for necessary .157 tests, CPU100C, GLM off and owner-waived leases/ports. Exactly one bounded synthetic HC comparison; no model inference/build/install/tuning/cleanup/deployment or future grant.')
p['comparison_contract']['arms'] = ['current-issue-fence', 'original-F32-raw-coefficient-loads']


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


runner = (O / 'window-runner.py').read_text()
body = function(runner, 'stage_bundle'); a = body.index('    if set(expected) != '); z = body.index(':\n', a)
runner = runner.replace(body, body[:a] + '    if set(expected) != ' + repr(set(local)) + body[z:])
body = function(runner, 'validate_preflight')
runner = runner.replace(body, 'def validate_preflight(info):\n    if info != ' +
    repr(b['binary']['build_info']) + ':\n        raise RuntimeError("fixture identity differs")\n')
body = function(runner, 'validate_scope')
node = next(n for n in ast.parse(body).body[0].body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
expected = {key: p[key] for key in ast.literal_eval(node.value)}
a = body.index('    expected='); z = body.index('\n', a)
runner = runner.replace(body, body[:a] + '    expected=' + repr(expected) + body[z:])
(H / 'window-runner.py').write_text(runner)
(H / 'external-check.py').write_text((O / 'external-check.py').read_text().replace(
    read(O / 'window-plan.json')['label'], p['label']))
test = (O / 'test-method.py').read_text()
old = "run=subprocess.run([str(stage/'fixture'),'--build-info'],capture_output=True,timeout=20);assert run.returncode==0\n identity=json.loads(run.stdout);keeper.validate_preflight(identity)"
assert test.count(old) == 1
test = test.replace(old, "identity=json.loads((R/" + repr(str((w / 'build-info.stdout').relative_to(R))) + ").read_text());keeper.validate_preflight(identity)")
test = test.replace("operator='hc-moe-register-even'", "operator='wrong-operator'")
(H / 'test-method.py').write_text(test)
names = ['tools/qualification/' + n for n in ('hc-next-weights-gpu.cpp', 'hc-next-weights-probe.hip',
    'hc-next-weights-probe.h', 'hc-next-weights-buffer.hpp', 'hc-next-weights-address.h',
    'hc-moe-next-gpu.cpp', 'hc-moe-register-even-gpu.cpp', 'hc-moe-wave-scale-graph.inc',
    'capture-loaded-main.cpp', 'capture-loaded-hip-code.hpp')]
names += [path for name, path in local.items() if name.startswith('review-hc-')]
p.update(source_sha256={n: sha(R / n) for n in names},
    runner_source_sha256=sha(H / 'window-runner.py'), launcher_sha256=sha(H / 'launch-window.py'),
    local_driver_sha256=sha(H / 'drive-window.py'),
    masked_fixture_preflight=dict(executed_in_R768=True, binary_sha256=b['binary']['sha256'],
        stdout_sha256=sha(w / 'build-info.stdout'), actual_exit_code=0,
        local_preflight_not_executed_missing_HSA_runtime=True))
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_started=False, staged_files=len(local))))
