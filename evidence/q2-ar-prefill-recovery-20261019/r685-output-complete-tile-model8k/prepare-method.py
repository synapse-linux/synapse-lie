# SPDX-License-Identifier: MIT
"""Current parent, same frontend/cache/walk; change only the qualified output leaf."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r677-iq2-header-reuse-model8k'
P = E / 'r683-output-fixed-component'
B = E / 'r684-output-complete-tile-model-preparation'
LABEL = 'lie-output-complete-tile-model8k-20261031-r685'
SCHEMA = 'synapse-lie.output-complete-tile-model8k.v1'
read = lambda p: json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[node.lineno - 1:node.end_lineno])
def replace(text, name, new):
    old = function(text, name)
    assert text.count(old) == 1
    return text.replace(old, new.rstrip() + '\n', 1)
assert not (H / 'method-draft.json').exists()
build = read(B / 'build-receipt.json')
assert build['passed'] and read(B / 'binding-verification.json')['passed']
assert read(B / 'model-build-corrected-thermal/result.json')['exit_code'] == 0
component = read(P / 'result.json')
assert component['passed'] and component['decision'] == 'RETAIN_COMPLETE_TILE_FOR_MATCHED_MODEL_QUALIFICATION'
for name, digest in build['source_sha256'].items():
    assert sha(R / name) == digest, name
for pin in [*build['binaries'].values(), *build['archives'].values(), build['qualified_object']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
old = read(O / 'window-plan.json')
p = copy.deepcopy(old)
prior = read(P / 'window-plan.json')
for name in ['walk-review.py', 'storage-inspect.py', 'window_progress.py', 'created-storage.json', 'reference-frontiers.json']:
    (H / name).write_bytes((O / name).read_bytes())
for name in ['launch-window.py', 'drive-window.py', 'collect.py', 'replay.py', 'external-check.py',
             'core-case.py', 'review.py', 'test-method.py', 'test-freeze.py']:
    text = (O / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
    text = text.replace('LIE_DIAG_IQ2_HEADER_REUSE', 'LIE_DIAG_OUTPUT_COMPLETE_TILE')
    text = text.replace('native_iq2_kernel', 'native_kernel').replace('candidate_iq2_kernel', 'candidate_kernel')
    text = text.replace('actual_header_reuse_IQ2', 'actual_output_complete_tile')
    (H / name).write_text(text)
profile = (E / 'r600-output-q8-address-model8k/profile-review.py').read_text()
profile = profile.replace('buffer32', 'complete_tile').replace('DenseF16OutputQ8AddressKernel', 'OutputFullTileKernel')
old_profile = (O / 'profile-review.py').read_text()
start = old_profile.index('    preparation=[x') if '    preparation=[x' in old_profile else old_profile.index('    preparation=[v')
stop = old_profile.index('    assert not any', start)
anchor = '    assert not any(row[\'Kernel_Name\']in(native,new)for _,_,row in decode)'
assert profile.count(anchor) == 1
profile = profile.replace(anchor, old_profile[start:stop] + anchor, 1)
profile = profile.replace('actual_complete_tile_launch_verified=candidate,performance_assessed=False)',
    'actual_complete_tile_launch_verified=candidate,HC_preparation_calls=len(preparation),performance_assessed=False)')
(H / 'profile-review.py').write_text(profile)
(H / 'build-receipt.json').write_bytes((B / 'build-receipt.json').read_bytes())
a = read(E / 'r682-output-fixed-preparation/ISA-audit.json')
names = {role: subprocess.check_output(['c++filt', a['resources'][key]['symbol']], text=True).strip()
         for role, key in [('parent', 'native'), ('candidate', 'full')]}
images = {'parent': a['normal_module'], 'candidate': build['qualified_image']}
assert old['expected_control_2k_counts'][names['parent']] == 36
for key in ['predecessor', 'previous_registry_event', 'previous_registry_sha256',
            'analysis_source_sha256', 'method_checks_sha256', 'native_iq2_kernel',
            'candidate_iq2_kernel', 'native_tail_kernel', 'expected_iq2_dispatch_counts', 'iq2_max_compact_rows']:
    p.pop(key, None)
source = dict(build['source_sha256'])
source.update({name: sha(R / name) for name in [
    'kernels/hip/qwen_flash/f16_projection_body.inc', 'tools/qualification/output-fixed-probe.hip',
    'tools/qualification/output-fixed-entry.inc', 'tools/qualification/output-fixed-compose.py',
    'include/lie/qwen_output_q8_address.h', 'src/models/qwen_output_q8_address.c']})
p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    hypothesis='Exact M2560/K6144/T2048 shape and complete-tile predicates with existing B-register staging; exact R682/R683 numerical object, original Q8/F16/F32 values and K16 order.',
    isolation='Same executable/path/fatbin; sole LIE_DIAG_OUTPUT_COMPLETE_TILE OFF/ON. Exact2048-row eligibility, native AR/tails/other shapes. Two8K diagnostic traces,two warmups,four C1AR PP2048/TG128 ABBA corpus walks.',
    base_acceptance_receipt='docs/development/validation/qwen-output-fixed-r683-2026-10-31.json',
    base_preparation_receipt=str((H / 'build-receipt.json').relative_to(R)), build_receipt_sha256=sha(H / 'build-receipt.json'),
    base_preparation_validation_sha256=sha(B / 'binding-verification.json'), component_verification_sha256=sha(P / 'publication-verification.json'),
    binary_source_sha256_at_build=build['source_sha256'], current_source_sha256=source, source_sha256=source,
    control_binary_sha256=build['binaries']['captured']['sha256'], candidate_binary_sha256=build['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=build['shared_fatbin_sha256'], hip_fatbin_sha256=build['shared_fatbin_sha256'],
    expected_image={role: dict(bytes=(R / pin['path']).stat().st_size, sha256=pin['sha256']) for role, pin in images.items()},
    loaded_module_audit_scope='Actual complete current native projection module and exact R682/R683 private module in both arms; all37 normal images statically exact, not a full runtime census.',
    loaded_module_audit_sha256=images['candidate']['sha256'], native_kernel=names['parent'], candidate_kernel=names['candidate'],
    expected_output_dispatch_counts=dict(per_chunk=36, chunks_per_profile=4, target_calls_per_profile=144),
    selector='Shared C17 exact2048-row/M2560/K6144/alignment/nonoverlap gate; existing native input/output/error ABI. Same candidate module residency in both eligible arms; no retry.',
    qualification='R683252full arrays/4032FP64/9graphs/images/timing;R68412C17/ASan/UBSan/LSan/host-residency tests,13 public-CMake refusals,actual public target builds and three client links. Model launch and rates pending.',
    predecessor_pending=prior['label'], predecessor_pending_plan_sha256=sha(P / 'window-plan.json'),
    predecessor_artifact_hashes=read(P / prior['label'] / 'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=False, private_OFF_module_residency_proven=False, performance_assessed=False)
binding = dict(passed=True, shared_frontends=True, C17_phase_owner=True, all37_selected_GPU_images_exact=True,
    accepted_full_function_metadata_exact=True, actual_host_call_chain_verified=True, complete_model_overhead_included=True,
    build_receipt_sha256=p['build_receipt_sha256'], binary_sha256=p['control_binary_sha256'], new_precision_narrowing=False,
    new_quantization=False, **{k: p[k] for k in ['native_kernel', 'candidate_kernel', 'expected_image']})
(H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
inputs = {name: str((H / name).relative_to(R)) for name in ['core-case.py', 'walk-review.py', 'profile-review.py', 'review.py',
    'storage-inspect.py', 'window_progress.py', 'created-storage.json', 'reference-frontiers.json', 'binding.json']}
inputs['tokens.json'] = old['local_inputs']['tokens.json']
inputs['qwen-bench'] = build['binaries']['captured']['path']
for role, pin in images.items():
    inputs['expected-' + role + '.hsaco'] = pin['path']
info = read(B / 'masked-captured.log')
p.update(local_inputs=inputs, staged_sha256={n: sha(R / path) for n, path in inputs.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in inputs.items()},
    expected_build_info={'qwen-control': info, 'qwen-candidate': info})
runner = (O / 'window-runner.py').read_text()
scope = function(runner, 'validate_scope')
nodes = ast.parse(scope).body[0].body
fixed = next(n for n in nodes if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
values = {k: p[k] for k in ast.literal_eval(fixed.value) if k in p}
for key in ['native_kernel', 'candidate_kernel', 'expected_output_dispatch_counts']:
    values[key] = p[key]
lines = scope.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr(values) + '\n']
runner = replace(runner, 'validate_scope', ''.join(lines))
(H / 'window-runner.py').write_text(runner)
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
test = (H / 'test-method.py').read_text().replace("OLD=E/'r662-q2-reuse4-model8k'", "OLD=E/'r677-iq2-header-reuse-model8k'")
test = test.replace('[256,1,1,1280,657,1]', '[256,1,1,4096,10,1]')
test = test.replace("   if name==p['native_tail_kernel']:shape=[256,1,1,2560,657,1]\n", '')
(H / 'test-method.py').write_text(test)
print(json.dumps(dict(passed=True, GPU_used=False, staged_files=len(inputs), same_binary=True, parent='R654', predecessor='R683')))
