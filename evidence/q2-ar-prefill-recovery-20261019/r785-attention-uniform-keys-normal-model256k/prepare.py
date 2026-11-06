# SPDX-License-Identifier: MIT
"""Bind normal source-built attention to the unchanged full-context model protocol."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r780-attention-uniform-keys-model256k'
N = E / 'r758-q8-cu-normal-model256k'
B = E / 'r784-attention-uniform-keys-normal-build-r3'
LABEL = 'lie-q2-attention-uniform-keys-normal-model256k-20261106-r785'
SCHEMA = 'synapse-lie.attention-uniform-keys-normal-model256k.v1'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(True)[node.lineno - 1:node.end_lineno])


def replace_function(source, name, body):
    old = function(source, name)
    assert source.count(old) == 1
    return source.replace(old, body.rstrip() + '\n', 1)


assert not (H / 'method-draft.json').exists()
assert read(O / 'finish-closed-result.json')['passed']
assert read(O / 'result.json')['decision']['retain_for_normal_delivery']
assert read(B / 'verification.json')['passed'] and read(B / 'external-check.json')['passed']
assert read(B / 'independent-collected-audit.json')['passed']
bp = read(B / 'masked-build-plan.json')
br = B / bp['label']
w = br / 'workspace'
b = read(w / 'build-receipt.json')
assert b['actual_CTests'] == 18 and b['all38_unrelated_images_exact']
assert not b['executor_recompiled'] and not b['C17_owner_recompiled']
old = read(O / 'window-plan.json')
normal = read(N / 'window-plan.json')
control = R / normal['local_inputs']['qwen-candidate']
candidate = w / b['binaries']['captured']['path']
assert sha(control) == normal['candidate_binary_sha256']
assert sha(candidate) == b['binaries']['captured']['sha256'] != sha(control)
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images = {}
for role, binary, wanted in [('parent', control, read(w / 'contract.json')['replaced_parent_image_sha256']),
                            ('candidate', candidate, b['normal_image_sha256'])]:
    extracted = extract_codeobjects(binary, H / ('source-images-' + role))
    assert len(extracted) == 39
    actual, = [path for path in extracted if sha(path) == wanted]
    target = H / ('expected-' + role + '.hsaco')
    shutil.copyfile(actual, target)
    images[role] = dict(bytes=target.stat().st_size, sha256=sha(target))
p = copy.deepcopy(old)
for key in ('predecessor', 'previous_registry_event', 'previous_registry_sha256',
            'method_checks_sha256', 'analysis_source_sha256', 'predecessor_artifact_hashes',
            'independent_post_release_artifact_review_sha256', 'original_frozen_build_review_passed'):
    p.pop(key, None)
manifest = read(B / 'workspace-inputs.json')
names = set(old['source_sha256']) | {'cmake/qwen-attention-tagged-model.cmake',
    'cmake/qwen-matrix.cmake', 'kernels/hip/qwen_flash/attention_uniform_keys_normal.hip',
    'kernels/hip/qwen_flash/attention_uniform_keys_normal_entry.inc',
    'third_party/gufo/qwen-attention-uniform-keys.json'}
sources = {name: sha(R / name) for name in sorted(names)}
assert all(sources[name] == manifest[name]['sha256'] for name in names)
specs = copy.deepcopy(old['case_specs'])
for spec in specs:
    spec['binary'] = 'qwen-candidate' if spec['candidate'] else 'qwen-control'
strong = read(br / 'strong-closure.json')
critical = ['workspace/build-receipt.json', 'workspace/host-contracts.xml',
            'workspace/linked-key.xml', 'independent-review.json']
critical += ['workspace/' + pin['path'] for pin in b['binaries'].values()]
pins = {name: strong['artifact_hashes'][name] for name in critical}
assert all(sha(br / name) == want for name, want in pins.items())
p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
    candidate_binary_sha256=sha(candidate), control_binary_sha256=sha(control),
    hip_fatbin_sha256=b['shared_fatbin_sha256'], control_hip_fatbin_sha256=normal['hip_fatbin_sha256'],
    expected_image=images, case_specs=specs, same_binary=False, same_executable_path=False,
    candidate_is_normal_default=True, variant_environment_variable=None,
    variant_environment_by_arm={'OFF': {}, 'ON': {}}, normal_default_changed=False,
    base_preparation_receipt=str((w / 'build-receipt.json').relative_to(R)),
    base_preparation_receipt_sha256=sha(w / 'build-receipt.json'),
    build_receipt_sha256=sha(w / 'build-receipt.json'),
    base_acceptance_receipt=str((O / 'result.json').relative_to(R)),
    loaded_module_audit_sha256=sha(br / 'independent-review.json'),
    binary_source_sha256_at_build={'control': normal['current_source_sha256'], 'candidate': sources},
    current_source_sha256=sources, source_sha256=sources,
    numerical_GPU_objects_recompiled=True, executor_recompiled=False,
    loaded_image_sources_by_arm={'OFF': {'parent': 'parent', 'candidate': 'parent'},
                                'ON': {'parent': 'candidate', 'candidate': 'candidate'}},
    loaded_module_audit_scope='Two wrapper roles alias each arm own exact attention image; no private other-arm module residency or full inventory claim.',
    selector='Existing automatic normal shared C17 ordinary-prefill owner; distinct saved R757/R784 executables, no private attention switch.',
    hypothesis='Qualify automatic normal-source delivery of the complete R780 positive; identical qualified arithmetic, phase/view boundary and other code objects.',
    isolation='R757 versus R784 normal executables. Unchanged canonical physical corpus, C1 AR/noMTP PP2048/chunk2048/TG128 through256K, full warmups and ABBA; RAM0/liveOFF/SSD0/force-snapshot auto, capacity262273/Yarn2. Two diagnostic TG1 traces kept outside throughput.',
    qualification='R777 numerical/full-array/graph gate; R780 complete private model positive; R784 exact normal HIP functions/resources/18CTests/three links/38unrelated images. Require actual automatic model dispatch, all768 full128-ID outputs, all128 frontiers and unchanged unrelated geometry/AR counts.',
    predecessor_pending=bp['label'], predecessor_pending_plan_sha256=sha(B / 'masked-build-plan.json'),
    predecessor_artifact_hashes=pins,
    expected_build_info={'qwen-control': normal['expected_build_info']['qwen-candidate'],
                         'qwen-candidate': read(w / 'masked-captured.stdout')})
for name in ('core-case.py', 'walk-review.py', 'review.py', 'profile-review.py',
             'storage-inspect.py', 'window_progress.py', 'created-storage.json',
             'launch-window.py', 'drive-window.py', 'collect.py', 'replay.py',
             'external-check.py', 'window-runner.py', 'test-method.py', 'test-freeze.py', 'freeze-plan.py'):
    s = (O / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
    (H / name).write_text(s)
core = (H / 'core-case.py').read_text()
core = core.replace(" env['LIE_DIAG_ATTENTION_UNIFORM_KEYS']='1'if spec['candidate']else'0'\n", '')
core = core.replace('same_binary=True', 'same_binary=False')
(H / 'core-case.py').write_text(core)
review = (H / 'review.py').read_text()
review = replace_function(review, 'expected_specs', 'def expected_specs():\n return ' + repr(specs))
review = review.replace("LIE_DIAG_ATTENTION_UNIFORM_KEYS='1'if s['candidate']else'0',", '')
review = review.replace("v['same_binary']is True", "v['same_binary']is False")
review = review.replace("b['binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-bench']",
    "b['binary_sha256_by_arm']=={'OFF':p['control_binary_sha256'],'ON':p['candidate_binary_sha256']}\n assert p['staged_sha256']['qwen-control']==p['control_binary_sha256'] and p['staged_sha256']['qwen-candidate']==p['candidate_binary_sha256']")
review = review.replace("p['same_binary'] is True and p['same_executable_path'] is True", "p['same_binary'] is False and p['same_executable_path'] is False")
review = review.replace("p['variant_environment_by_arm']=={'OFF':'0','ON':'1'}", "p['candidate_is_normal_default'] is True and p['variant_environment_by_arm']=={'OFF':{},'ON':{}}")
review = review.replace('private_OFF_module_residency_proven=True', 'private_OFF_module_residency_proven=False')
review = review.replace('all39_selected_GPU_images_exact', 'all38_unrelated_GPU_images_exact')
(H / 'review.py').write_text(review)
binding = read(O / 'binding.json')
binding.pop('binary_sha256')
binding.pop('all39_selected_GPU_images_exact')
binding['all38_unrelated_GPU_images_exact'] = True
binding.update(binary_sha256_by_arm={'OFF': sha(control), 'ON': sha(candidate)},
    build_receipt_sha256=sha(w / 'build-receipt.json'), expected_image=images,
    host_call_chain_evidence='Actual normal-source object;18 CTests including real compiler handle address;three normal frontend links and all38 unrelated images exact.',
    normal_model_execution_verified=False)
(H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
inputs = dict(old['local_inputs'])
inputs.pop('qwen-bench')
inputs.update({'qwen-control': str(control.relative_to(R)), 'qwen-candidate': str(candidate.relative_to(R))})
for name in inputs:
    if (H / name).is_file():
        inputs[name] = str((H / name).relative_to(R))
p.update(local_inputs=inputs, staged_sha256={n: sha(R / path) for n, path in inputs.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in inputs.items()})
runner = (H / 'window-runner.py').read_text()
normal_runner = (N / 'window-runner.py').read_text()
for name in ('stage_bundle', 'main', 'validate_scope'):
    runner = replace_function(runner, name, function(normal_runner, name).replace(normal['label'], LABEL).replace(normal['schema'], SCHEMA))
runner = replace_function(runner, 'expected_specs', function(review, 'expected_specs'))
tree = ast.parse(runner)
validate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
fixed = next(n for n in validate.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
old_validate = next(n for n in ast.parse((O / 'window-runner.py').read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
keys = set(ast.literal_eval(next(n.value for n in old_validate.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))))
lines = runner.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr({key: p[key] for key in sorted(keys)}) + '\n']
runner = ''.join(lines)
(H / 'window-runner.py').write_text(runner)
test = (H / 'test-method.py').read_text()
test = test.replace("['qwen-bench','review.py'", "['qwen-control','qwen-candidate','review.py'")
test = test.replace("['qwen-bench']='0'*64", "['qwen-control']='0'*64")
test = test.replace("assert newmain==oldmain", "assert newmain==oldmain.replace(\"str(root / 'qwen-bench')\", \"str(root / name)\")")
test = test.replace("assert str(absent/'qwen-bench')in args and env['LIE_DIAG_ATTENTION_UNIFORM_KEYS']==('1'if s['candidate']else'0')",
    "assert str(absent/s['binary'])in args and 'LIE_DIAG_ATTENTION_UNIFORM_KEYS' not in env")
test = test.replace("core.command_record(absent,i,p)['same_binary']is True", "core.command_record(absent,i,p)['same_binary']is False")
(H / 'test-method.py').write_text(test)
freeze = (H / 'freeze-plan.py').read_text().replace("P=H.parent/'r779-attention-uniform-keys-model-build'", "P=H.parent/'r784-attention-uniform-keys-normal-build-r3'")
closed = function((N / 'freeze-plan.py').read_text(), 'closed_predecessor')
closed = closed.replace("review['actual_CTests'] == 26", "review['actual_CTests'] == 18").replace("== 7364", "== 7509")
freeze = replace_function(freeze, 'closed_predecessor', closed)
freeze = freeze.replace('workload_passed=False,actual_exit_code=1,independent_retirement_verified=True,independent_post_release_static_review_passed=True,original_failed_review_preserved=True',
                        'workload_passed=True,actual_exit_code=0,independent_retirement_verified=True')
(H / 'freeze-plan.py').write_text(freeze)
for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                  ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[key] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
for path in H.glob('*.py'):
    ast.parse(path.read_bytes())
print(json.dumps(dict(passed=True, GPU_used=False, normal_artifacts_bound=True,
    cases=8, frontiers=128, staged_files=len(inputs), private_selector_removed=True)))
