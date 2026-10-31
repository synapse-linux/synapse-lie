# SPDX-License-Identifier: MIT
"""Fresh model scope: corrected host key and an independently checked SSM selector."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r699-ssm-group8-model8k'
B = E / 'r700-ssm-group8-residency-fix'
LABEL = 'lie-ssm-group8-model8k-20261101-r701'
read = lambda p: json.loads(p.read_text())
def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()
def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[node.lineno - 1:node.end_lineno])
def replace(text, name, new):
    old = function(text, name)
    assert text.count(old) == 1
    return text.replace(old, new.rstrip() + '\n', 1)

assert not (H / 'method-draft.json').exists()
build = read(B / 'build-receipt.json')
assert build['passed'] and build['actual_old_key_mutant_rejected']
assert read(B / 'build-thermal/result.json')['exit_code'] == 0
assert read(O / 'failure-audit.json')['audit_passed']
for name, want in build['source_sha256'].items():
    assert sha(R / name) == want, name
for pin in [*build['binaries'].values(), *build['archives'].values(), build['qualified_object']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
old = read(O / 'window-plan.json')
p = copy.deepcopy(old)
for name in ['walk-review.py', 'storage-inspect.py', 'window_progress.py',
             'created-storage.json', 'reference-frontiers.json', 'profile-review.py']:
    (H / name).write_bytes((O / name).read_bytes())
for name in ['launch-window.py', 'drive-window.py', 'collect.py', 'replay.py', 'external-check.py',
             'core-case.py', 'review.py', 'test-method.py', 'test-freeze.py']:
    text = (O / name).read_text().replace(old['label'], LABEL)
    text = text.replace('LIE_DIAG_OUTPUT_COMPLETE_TILE', 'LIE_DIAG_SSM_GROUP8')
    (H / name).write_text(text)

# The launcher and independent reader must name the real production selector.
# Keep the CPU regression against the actual saved stale launcher as well.
test = (H / 'test-method.py').read_text()
anchor = "  (r/(stem+'-command.json')).write_text(json.dumps(c.command_record(r,i,p)))"
assert test.count(anchor) == 1
test = test.replace(anchor, """  actual=c.command_record(r,i,p)
  assert actual['env_delta']['LIE_DIAG_SSM_GROUP8']==('1'if spec['candidate']else'0')
  assert 'LIE_DIAG_OUTPUT_COMPLETE_TILE'not in actual['env_delta']
  (r/(stem+'-command.json')).write_text(json.dumps(actual))""")
anchor = " result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_original_model_frontiers']==26"
assert test.count(anchor) == 1
test = test.replace(anchor, """ stale=module('retained_R699_stale_case',E/'r699-ssm-group8-model8k/core-case.py')
 for index in [0,1]:
  f=r/(str(index)+'-'+p['cases'][index]+'-command.json');raw=f.read_bytes()
  f.write_text(json.dumps(stale.command_record(r,index,p)))
  reject('actual saved R699 stale selector '+str(index),lambda:m.command(r,index,p))
  f.write_bytes(raw)
""" + anchor)
(H / 'test-method.py').write_text(test)
(H / 'build-receipt.json').write_bytes((B / 'build-receipt.json').read_bytes())
for name in ['predecessor', 'previous_registry_event', 'previous_registry_sha256',
             'analysis_source_sha256', 'method_checks_sha256']:
    p.pop(name, None)
source = dict(old['source_sha256'])
source.update(build['source_sha256'])
source = {name: sha(R / name) for name in source}
p.update(label=LABEL, method_only_draft=True,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,
    binary_or_kernel_rebuilt=True, numerical_GPU_objects_recompiled=False,
    base_preparation_receipt=str((H / 'build-receipt.json').relative_to(R)),
    build_receipt_sha256=sha(H / 'build-receipt.json'),
    binary_source_sha256_at_build=build['source_sha256'], source_sha256=source, current_source_sha256=source,
    control_binary_sha256=build['binaries']['captured']['sha256'],
    candidate_binary_sha256=build['binaries']['captured']['sha256'],
    hip_fatbin_sha256=build['shared_fatbin_sha256'], control_hip_fatbin_sha256=build['shared_fatbin_sha256'],
    qualification='Exact R697 operator numerics retained. R70014host/sanitizer tests, compiler-generated HIP key audit, actual linked bridge and rejection of actual old-key object pass. R699 failure/retirement preserved; new independent selector regression rejects actual old runner. Model launch/images/rates remain pending.',
    selector='Shared C17 exact2048-row shape/span gate; LIE_DIAG_SSM_GROUP8 OFF/ON. HIP function lookup uses exact saved handle address, not stored stub. Native AR/tails/other shapes retained.',
    variant_environment_variable='LIE_DIAG_SSM_GROUP8',
    corrected_host_lookup_key=True, corrected_stale_benchmark_selector=True,
    predecessor_pending=old['label'], predecessor_pending_plan_sha256=sha(O / 'window-plan.json'),
    predecessor_artifact_hashes=read(O / old['label'] / 'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=True)
binding = read(O / 'binding.json')
binding.update(build_receipt_sha256=p['build_receipt_sha256'], binary_sha256=p['control_binary_sha256'],
    actual_linked_residency_interceptor=True, actual_old_key_mutant_rejected=True,
    compiler_key_proof_sha256=sha(B / 'compiler-key-proof.json'),
    actual_host_call_chain_scope='Retained exact C17 submit/caller from R698; corrected host-only HIP key. Model gate pending.')
(H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
inputs = dict(old['local_inputs'])
for name in list(inputs):
    if (H / name).exists(): inputs[name] = str((H / name).relative_to(R))
inputs['qwen-bench'] = build['binaries']['captured']['path']
p.update(local_inputs=inputs, staged_sha256={n: sha(R / path) for n, path in inputs.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in inputs.items()},
    expected_build_info={'qwen-control': read(B / 'masked-captured.log'), 'qwen-candidate': read(B / 'masked-captured.log')})
runner = (O / 'window-runner.py').read_text()
scope = function(runner, 'validate_scope')
fixed = next(n for n in ast.parse(scope).body[0].body if isinstance(n, ast.Assign) and
             any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
values = {key: p[key] for key in ast.literal_eval(fixed.value)}
for key in ['variant_environment_variable', 'corrected_host_lookup_key',
            'corrected_stale_benchmark_selector', 'numerical_GPU_objects_recompiled']:
    values[key] = p[key]
lines = scope.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr(values) + '\n']
(H / 'window-runner.py').write_text(replace(runner, 'validate_scope', ''.join(lines)))
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')

freeze = (O / 'freeze-plan.py').read_text().replace("P = H.parent / 'r697-ssm-grid8-component'", "P = H.parent / 'r699-ssm-group8-model8k'")
assert "P = H.parent / 'r699-ssm-group8-model8k'" in freeze
closed = '''def closed_predecessor(plan):
    prior, verified = read(P/'window-plan.json'), read(P/'verification.json')
    failure = read(P/'failure-audit.json')
    root = P/prior['label']
    strong, release = read(root/'strong-closure.json'), read(root/'release.json')
    external, driver = read(P/'external-check.json'), read(P/'actual-window-driver-result.json')
    assert failure['audit_passed'] and failure['workload_passed'] is False
    assert failure['retirement_verified'] and failure['model_PP_TG_measured'] is False
    assert failure['attempted_commands']==1 and failure['partial_model_GPU_dispatches']==1855
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==1
    assert not driver['timeout'] and driver['error'] is None
    assert not verified['passed'] and verified['external_passed'] and external['passed']
    assert read(P/'failure-audit-thermal/result.json')['exit_code']==0
    assert sha(P/'external-check.py')==prior['external_checker_sha256']==verified['external_checker_sha256']
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']==failure['strong_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']==failure['release_sha256']
    assert strong['passed'] is False and release['passed'] is False
    assert strong['commands']==[dict(case='profile-control-8192',index=0,actual_exit_code=1)]
    assert strong['observer_error'] is None
    assert not release['future_grant'] and release['lease_policy']=='owner-waived-five-fds'
    assert len(external['scans'])==2
    assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==failure['artifact_hashes_verified']==30
    assert strong['artifact_hashes']==plan['predecessor_artifact_hashes']
    for name,want in strong['artifact_hashes'].items():
        assert sha(R/prior['local_inputs'][name] if name=='qwen-bench' else root/name)==want,name
    assert plan['predecessor_pending']==prior['label']
    return prior, verified
'''
(H / 'freeze-plan.py').write_text(replace(freeze, 'closed_predecessor', closed))
print(json.dumps(dict(passed=True, GPU_used=False, same_numerical_objects=True,
    host_lookup_corrected=True, actual_old_runner_regression_added=True,
    predecessor_failed_but_retired=True, staged_files=len(inputs))))
