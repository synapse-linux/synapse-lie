# SPDX-License-Identifier: MIT
"""Bind the qualified normal Q8 artifact to the retained full-context protocol."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
N = E / 'r720-attention-tagged-normal-model256k'
Q = E / 'r746-q8-cu-mode-model256k'
B = E / 'r757-q8-cu-normal-build-r6'
LABEL = 'lie-q8-cu-normal-model256k-20261105-r758'
SCHEMA = 'synapse-lie.q8-cu-normal-model256k.v1'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[node.lineno - 1:node.end_lineno])


def replace_function(text, name, new):
    old = function(text, name)
    assert text.count(old) == 1
    return text.replace(old, new.rstrip() + '\n', 1)


assert not (H / 'method-draft.json').exists()
old, q = read(N / 'window-plan.json'), read(Q / 'window-plan.json')
assert read(N / 'verification.json')['passed'] and read(Q / 'verification.json')['passed']
assert read(Q / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
bp = read(B / 'masked-build-plan.json')
br = B / bp['label']
build, verified = read(br / 'workspace/build-receipt.json'), read(B / 'verification.json')
assert build['passed'] and verified['passed'] and verified['external_passed']
assert build['actual_CTests'] == 26 and build['all38_original_images_exact']
assert build['qualified_CU_function_and_metadata_exact']
candidate = br / 'workspace' / build['binaries']['captured']['path']
control = R / old['local_inputs']['qwen-candidate']
assert sha(control) == old['candidate_binary_sha256']
assert sha(candidate) == build['binaries']['captured']['sha256']
assert sha(control) != sha(candidate)

# Extract only executable bytes, never model payloads. Preserve the accepted
# native Q8 image and identify the newly compiled normal CU image by full hash.
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects

cu_images = extract_codeobjects(candidate, H / 'normal-candidate-images')
cu, = [p for p in cu_images if sha(p) == build['normal_CU_image_sha256']]
parent = R / q['local_inputs']['expected-parent.hsaco']
assert sha(parent) == q['expected_image']['parent']['sha256']
control_images = extract_codeobjects(control, H / 'normal-control-images')
assert any(p.read_bytes() == parent.read_bytes() for p in control_images)
assert any(p.read_bytes() == parent.read_bytes() for p in cu_images)
assert len(control_images) == 38 and len(cu_images) == 39

p = copy.deepcopy(old)
for key in list(p):
    if key in {'predecessor', 'previous_registry_event', 'previous_registry_sha256',
            'analysis_source_sha256', 'method_checks_sha256', 'expected_attention_dispatch_counts',
            'candidate_attention_kernel', 'native_attention_kernel', 'candidate_early_kernel',
            'native_early_kernel', 'native_dense_kernel', 'control_is_saved_selected_R584',
            'reference_is_R482_same_binary'}:
        p.pop(key)
source_names = set(q['source_sha256']) | {
    'src/models/qwen_q8_cu_submit.c', 'src/models/qwen_kernel_plan.c',
    'kernels/hip/qwen_flash/q8_cu_residency.hip', 'cmake/qwen-q8-cu-mode.cmake',
    'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json',
    'include/lie/hip_qwen_vector.h', 'include/lie/qwen_matrix.h'}
current_sources = {name: sha(R / name) for name in sorted(source_names)}
manifest = read(B / 'workspace-inputs.json')
compiled_sources = {name: manifest[name]['sha256'] for name in source_names if name in manifest}
for name, digest in compiled_sources.items():
    assert current_sources[name] == digest, name
critical = ['workspace/build-receipt.json', 'workspace/CTest.xml', 'independent-review.json']
critical += ['workspace/' + x['path'] for x in build['binaries'].values()]
strong = read(br / 'strong-closure.json')
predecessor_artifacts = {name: strong['artifact_hashes'][name] for name in critical}
assert all(sha(br / name) == digest for name, digest in predecessor_artifacts.items())
p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    base_preparation_receipt=str((br / 'workspace/build-receipt.json').relative_to(R)),
    base_preparation_receipt_sha256=sha(br / 'workspace/build-receipt.json'),
    build_receipt_sha256=sha(br / 'workspace/build-receipt.json'),
    base_acceptance_receipt='docs/development/validation/qwen-q8-cu-mode-model256k-r746-2026-11-05.json',
    component_verification_sha256=q['component_verification_sha256'],
    loaded_module_audit_sha256=sha(br / 'independent-review.json'),
    binary_source_sha256_at_build={'OFF': old['binary_source_sha256_at_build'], 'ON': compiled_sources},
    source_sha256=current_sources, current_source_sha256=current_sources,
    candidate_binary_sha256=sha(candidate), control_binary_sha256=sha(control),
    control_hip_fatbin_sha256=old['hip_fatbin_sha256'],
    hip_fatbin_sha256=build['shared_fatbin_sha256'],
    native_kernel=q['native_kernel'], candidate_kernel=q['candidate_kernel'], pack_kernel=q['pack_kernel'],
    expected_control_2k_counts=q['expected_control_2k_counts'],
    expected_target_dispatch_counts=q['expected_target_dispatch_counts'],
    expected_image={'parent': dict(bytes=parent.stat().st_size, sha256=sha(parent)),
        'candidate': dict(bytes=cu.stat().st_size, sha256=sha(cu))},
    candidate_is_normal_default=True, normal_default_changed=False,
    normal_selected='R718', control_is_saved_selected_R718=True,
    normal_artifact_promoted=False, selector='Automatic normal C17 Q8 owner; distinct saved executables; no selection environment variable.',
    hypothesis='Qualify normal automatic CU delivery against selected R718 through all128 physical frontiers; original arithmetic and formats, no new context selector.',
    isolation='Two saved normal executables;two256K TG1 traces,two full process warmups,four2K..256K ABBA walks. PP2048/chunk2048/TG128,C1AR,noMTP,same IDs/capacity/Yarn2/cache/checkpoint protocol.',
    qualification='R743 full arrays/FP64/graphs;R746 exact original-model2K..256K positive;R757 normal HIP/key26CTests/three clients/native38images exact. Require all768 full output streams,all128frontiers,48ordinaryAR targetcalls/profile and unchanged other geometry.',
    predecessor_artifact_hashes=predecessor_artifacts,
    predecessor_pending=bp['label'], predecessor_pending_plan_sha256=sha(B / 'masked-build-plan.json'),
    prior_private_model_qualification=dict(plan_sha256=sha(Q / 'window-plan.json'),
        verification_sha256=sha(Q / 'verification.json'), normal_delivery_not_previously_measured=True),
    prior_component_qualification=dict(experiment='R743', numerical_gate='103full pairs/76FP64/graphs',
        operator_timings_verified=True, accepted_small_positive=True),
    loaded_module_audit_scope='Control capture roles alias the exact native Q8 module; candidate requires both native and normal CU modules. Complete loaded inventory is not claimed.',
    output_witness=q['output_witness'],
    loaded_image_scope_by_arm={'OFF': ['parent', 'candidate'], 'ON': ['parent', 'candidate']},
    loaded_image_sources_by_arm={'OFF': {'parent': 'parent', 'candidate': 'parent'},
        'ON': {'parent': 'parent', 'candidate': 'candidate'}})
for name in ('core-case.py', 'walk-review.py', 'review.py', 'storage-inspect.py',
        'window_progress.py', 'created-storage.json', 'launch-window.py', 'drive-window.py',
        'external-check.py', 'window-runner.py', 'test-method.py', 'bootstrap.json'):
    s = (N / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
    (H / name).write_text(s)
(H / 'walk-review.py').write_bytes((Q / 'walk-review.py').read_bytes())
(H / 'profile-review.py').write_bytes((Q / 'profile-review.py').read_bytes())
s = (H / 'core-case.py').read_text()
s = s.replace(" env['LIE_DIAG_SSM_Q8_BUFFER']='0'\n env['LIE_DIAG_SSM_LDS_COLOUR']='0'\n", '')
(H / 'core-case.py').write_text(s)
s = (H / 'review.py').read_text().replace("LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',", '')
s = s.replace("assert b['all37_selected_GPU_images_exact']", "assert b['all38_selected_GPU_images_exact']")
s = s.replace("p['normal_default_changed'] is True", "p['normal_default_changed'] is False")
s = s.replace("['native_attention_kernel','candidate_attention_kernel','expected_image']", "['native_kernel','candidate_kernel','expected_image']")
s = s.replace('actual_early_late_compact_tag_attention_launches_verified=True', 'actual_Q8_CU_mode_launches_verified=True')
s = s.replace('normal_default_changed=True,quality_assessed=False', 'normal_default_changed=False,quality_assessed=False')
s = s.replace(" return dict(direct_original=True", " return dict(HC_preparation=hc_ready(r,stem,p),direct_original=True")
s = s.replace("if __name__=='__main__':", function((Q / 'review.py').read_text(), 'hc_ready') + "\n\nif __name__=='__main__':")
(H / 'review.py').write_text(s)
s = (Q / 'test-method.py').read_text()
s = s.replace("OLD=E/'r685-output-complete-tile-model8k'", "OLD=E/'r720-attention-tagged-normal-model256k'")
s = s.replace("assert p['staged_sha256']['qwen-bench']==p['control_binary_sha256']==p['candidate_binary_sha256']", "assert p['staged_sha256']['qwen-control']==p['control_binary_sha256']\nassert p['staged_sha256']['qwen-candidate']==p['candidate_binary_sha256']\nassert p['control_binary_sha256']!=p['candidate_binary_sha256']")
s = s.replace("assert all(s['binary']=='qwen-bench'for s in p['case_specs'])", "assert all(s['binary']==('qwen-candidate'if s['candidate']else'qwen-control')for s in p['case_specs'])")
s = s.replace("p['same_binary']is True and p['same_executable_path']is True and p['candidate_is_normal_default']is False", "p['same_binary']is False and p['same_executable_path']is False and p['candidate_is_normal_default']is True")
s = s.replace("lambda q:q.__setitem__('same_binary',False)", "lambda q:q.__setitem__('same_binary',True)")
s = s.replace("assert actual['env_delta']['LIE_DIAG_Q8_CU_MODE']==('1'if spec['candidate']else'0')", "assert 'LIE_DIAG_Q8_CU_MODE'not in actual['env_delta']")
s = s.replace("lambda q:q.__setitem__('same_binary',False)", "lambda q:q.__setitem__('same_binary',True)")
s = s.replace("f=dummy/'qwen-bench'", "f=dummy/'qwen-control'")
s = s.replace('staged_files=13', 'staged_files=14')
(H / 'test-method.py').write_text(s)
binding = dict(passed=True, shared_frontends=True, C17_phase_owner=True,
    all38_selected_GPU_images_exact=True, accepted_full_function_metadata_exact=True,
    actual_host_call_chain_verified=True, complete_model_overhead_included=True,
    build_receipt_sha256=p['build_receipt_sha256'],
    binary_sha256_by_arm={'OFF': sha(control), 'ON': sha(candidate)},
    new_precision_narrowing=False, new_quantization=False,
    native_kernel=p['native_kernel'], candidate_kernel=p['candidate_kernel'],
    expected_image=p['expected_image'], model_launch_verified=False,
    actual_linked_key_intercepted=True, control_capture_roles_alias_same_native=True)
(H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
(H / 'reference-frontiers.json').write_bytes((Q / 'reference-frontiers.json').read_bytes())
inputs = dict(old['local_inputs'])
for name in inputs:
    if (H / name).is_file(): inputs[name] = str((H / name).relative_to(R))
inputs.update({'qwen-control': str(control.relative_to(R)),
    'qwen-candidate': str(candidate.relative_to(R)),
    'expected-parent.hsaco': str(parent.relative_to(R)),
    'expected-candidate.hsaco': str(cu.relative_to(R))})
p.update(local_inputs=inputs, staged_sha256={n: sha(R / path) for n, path in inputs.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in inputs.items()})
runner = (H / 'window-runner.py').read_text()
node = next(n for n in ast.parse(runner).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
fixed = next(n for n in node.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
keys = set(ast.literal_eval(fixed.value))
keys -= {'native_attention_kernel', 'candidate_attention_kernel', 'native_early_kernel',
    'candidate_early_kernel', 'native_dense_kernel', 'expected_attention_dispatch_counts',
    'control_is_saved_selected_R584', 'reference_is_R482_same_binary'}
keys |= {'native_kernel', 'candidate_kernel', 'pack_kernel', 'expected_control_2k_counts',
    'expected_target_dispatch_counts', 'control_is_saved_selected_R718'}
lines = runner.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr({k: p[k] for k in sorted(keys)}) + '\n']
(H / 'window-runner.py').write_text(''.join(lines))
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
        ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
for f in H.glob('*.py'): ast.parse(f.read_bytes(), filename=str(f))
print(json.dumps(dict(passed=True, GPU_used=False, method_prepared=True,
    control_binary_sha256=sha(control), candidate_binary_sha256=sha(candidate),
    numerical_or_benchmark_change=False, staged_files=len(inputs),
    physical_frontiers=128, full_output_streams=768)))
