# SPDX-License-Identifier: MIT
"""Connect existing owned lifecycle to the saved F32 client; no target call."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
B = H.parent / 'r897-original-f32-matched-build-kit'
LABEL = 'lie-original-f32-numerical-20261109-r898'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
old = read(B / 'masked-build-plan.json')
live = read(H / 'read-live.stdout')
assert live['passed'] and read(H / 'read-live-exit.json')['actual_exit_code'] == 0
assert read(B / 'verification.json')['passed']
collected = B / old['label']
build = read(collected / 'workspace/build/build-result.json')
remote = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / old['label']
numerical = str(remote / 'workspace' / build['numerical_client']['path'])
installed = [x['path'] for x in old['installed_files']] + [numerical, '/opt/rocm/bin/rocprofv3']
staged = {'core-case.py', 'review.py', 'extract.py', 'catalog.py', 'window-runner.py', 'owned-helpers.py'}
for source, name in [('tools/qualification/qwen_f32_stack_run_review.py', 'review.py'),
                     ('tools/qualification/qwen_f32_stack_inputs.py', 'extract.py'),
                     ('tools/glm53-inspect-header.py', 'catalog.py')]:
    shutil.copyfile(R / source, H / name)
shutil.copyfile(B / 'owned-build-helpers.py', H / 'owned-helpers.py')
source = (B / 'build-controller.py').read_text()
source = source.replace(old['label'], LABEL)
source = source.replace('bounded CPU-only build keeper', 'bounded original-F32 numerical keeper')
source = source.replace('Bounded CPU-only build keeper', 'Bounded original-F32 numerical keeper')
source = source.replace('synapse-lie.original-f32-matched-build.v1', 'lie.original-f32-numerical.v1')
source = source.replace('GPU_masked=True', 'GPU_masked=False')
source = source.replace('model_payload_access=False', 'model_payload_access=True')
source = source.replace('build_seconds=2700, review_seconds=600, whole_seconds=3600',
                        'build_seconds=1200, review_seconds=600, whole_seconds=2400')
source = source.replace("    def no_gpu(group, known, expired):\n        assert not method.kfd(), 'GPU client appeared during masked build'\n        return []\n    method.owned_kfd_snapshot = no_gpu\n", '')
source = source.replace("[('build', 'build-case.py', plan['build_seconds']),", "[('fixture', 'core-case.py', plan['build_seconds']),")
source = source.replace("('review', 'build-review.py', plan['review_seconds'])", "('review', 'review.py', plan['review_seconds'])")
source = source.replace('owned-build-helpers.py', 'owned-helpers.py')
source = source.replace('gpu_masked=True)', "gpu_masked=role == 'review')")
tree = ast.parse(source)
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id in ('STAGED', 'INSTALLED') for x in node.targets):
        start, end = node.lineno - 1, node.end_lineno
        lines = source.splitlines(True)
        name = node.targets[0].id
        lines[start:end] = [name + ' = ' + repr(staged if name == 'STAGED' else installed) + '\n']
        source = ''.join(lines)
        # Both original assignments occupy exactly one physical source line.
source = source.replace("    assert plan['model_assets'] and plan['previous_registry_event']['event'] == 'window_release'",
'''    assert plan['model_assets'] and plan['previous_registry_event']['event'] == 'window_release'
    assert plan['performance_assessed'] is False
    assert plan['numerical_client'] == ''' + repr(numerical) + '''
    assert plan['numerical_client_sha256'] == ''' + repr(build['numerical_client']['sha256']) + '''
    assert plan['per_case_seconds'] == 120
    assert plan['profiled_case_indices'] == [14, 22]
    expected = [dict(role=role, rows=rows, mode=mode)
        for role in ('router', 'alpha-beta') for rows in (1,2,4,8,9,16,32,2048)
        for mode in ('decode', 'prefill', 'batch')]
    assert plan['case_specs'] == expected''')
(H / 'window-runner.py').write_text(source)
ast.parse(source)
launch = (B / 'launch-build.py').read_text().replace('masked-build-plan', 'window-plan').replace('build-controller.py', 'window-runner.py').replace('masked-build-method-checks.json', 'scope-method-checks.json')
launch = launch.replace('"GPU_masked": True', '"GPU_masked": False')
(H / 'launch-window.py').write_text(launch)
driver = (B / 'drive-build.py').read_text().replace('masked-build-plan', 'window-plan').replace('launch-build.py', 'launch-window.py').replace('actual-masked-build', 'actual-numerical')
(H / 'drive-window.py').write_text(driver)
collection = (B / 'collect-build.py').read_text().replace('actual-masked-build-driver-result.json', 'actual-numerical-driver-result.json').replace('masked-build-plan', 'window-plan').replace('external-build-check.py', 'external-check.py')
collection = collection.replace('GPU_masked=True, model_inference=False', 'GPU_masked=False, model_inference=False')
(H / 'collect.py').write_text(collection)
(H / 'safe-extraction.py').write_bytes((B / 'safe-extraction.py').read_bytes())
(H / 'external-check.py').write_text((B / 'external-build-check.py').read_text().replace(old['label'], LABEL))

precision = R / 'evidence/q2-ar-prefill-recovery-20261019/r188-original-precision-range'
original = read(precision / 'plan.json');audit = read(precision / 'remote-audit.json')
assert original['catalog_sha256'] == audit['catalog_sha256']
assert sha(H / 'catalog.py') == original['source_sha256']['tools/glm53-inspect-header.py']
names = ['blk.0.ffn_gate_inp.weight', 'blk.0.ffn_gate_inp_shexp.weight',
         'blk.0.ssm_alpha.weight', 'blk.0.ssm_beta.weight']
descriptors = {x['name']:x for x in original['tensors']}
pins = {x['name']:x['original_tensor_sha256'] for x in audit['tensors']}
inputs = dict(schema='lie.original-f32-stack-inputs.v1', model_path=original['model_path'],
    model_identity=live['model_identity'], payload_bytes=6236160,
    catalog_reader_sha256=sha(H / 'catalog.py'), catalog_sha256=original['catalog_sha256'],
    tensors=[dict(descriptors[name], type=0, sha256=pins[name]) for name in names])
plan = dict(old)
for name in ('test_fixture_only_not_admission','actual_predecessor_read_sha256', 'actual_build_input_read_sha256'):
    plan.pop(name, None)
plan.update(schema='lie.original-f32-numerical.v1', label=LABEL, GPU_masked=False,
    model_payload_access=True, performance_assessed=False, build_seconds=1200,
    review_seconds=600, whole_seconds=2400, per_case_seconds=120,
    previous_registry_sha256=live['previous_registry_sha256'], previous_registry_event=live['registry_tail'],
    numerical_client=numerical, numerical_client_sha256=build['numerical_client']['sha256'],
    profiler_path='/opt/rocm/bin/rocprofv3', original_inputs=inputs,
    catalog_read_limit_bytes=3 * 32 * 1024**2, original_payload_limit_bytes=6236160,
    full_model_hash=False, new_numerical_GPU_compile=False, new_host_compile_or_link=False,
    profiled_case_indices=[14,22],
    case_specs=[dict(role=role, rows=rows, mode=mode) for role in ('router','alpha-beta')
        for rows in (1,2,4,8,9,16,32,2048) for mode in ('decode','prefill','batch')],
    original_precision_plan_sha256=sha(precision / 'plan.json'),
    original_precision_audit_sha256=sha(precision / 'remote-audit.json'),
    model_owner_or_quality_qualified=False, loaded_code_object_bytes_verified=False,
    authorization_basis='Standing direct owner authorization for .157 tests; owner-waived FD/port policy; fresh live predecessor/KFD/model/thermal/resource checks before stage; this scope only, no future grant.')
plan['local_inputs'] = {name:str((H / name).relative_to(R)) for name in staged}
plan['staged_sha256'] = {name:sha(H / name) for name in staged}
plan['staged_sizes'] = {name:(H / name).stat().st_size for name in staged}
plan['installed_files'] = list(old['installed_files']) + [dict(path=numerical,
    bytes=(collected / 'workspace' / build['numerical_client']['path']).stat().st_size,
    sha256=build['numerical_client']['sha256']), dict(path=plan['profiler_path'], bytes=1, sha256='0'*64)]
plan['test_fixture_only_not_admission'] = True
(H / 'validation-fixture.json').write_text(json.dumps(plan, indent=2) + '\n')
(H / 'preparation.json').write_text(json.dumps(dict(passed=True, staged_sources=sorted(staged),
    helper_source_sha256=sha(H / 'owned-helpers.py'), immutable_fixture_source_sha256=sha(R / 'tools/qualification/qwen_f32_stack_gpu.c'),
    source_execution_cases=48, epochs=144, model_inference=False, remote_stage=False,
    numerical_GPU_qualification=False, future_grant=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, prepared_cases=48, remote_stage=False, GPU_used=False)))
