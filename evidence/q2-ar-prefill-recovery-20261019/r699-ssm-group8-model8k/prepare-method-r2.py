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
O = E / 'r685-output-complete-tile-model8k'
P = E / 'r697-ssm-grid8-component'
B = E / 'r698-ssm-group8-model-preparation'
LABEL = 'lie-ssm-group8-model8k-20261101-r699'
SCHEMA = 'synapse-lie.ssm-group8-model8k.v1'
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
assert read(B / 'model-build-thermal/result.json')['exit_code'] == 0
component = read(P / 'result.json')
assert read(B / 'call-chain.json')['passed']
assert component['passed'] and component['decision'] == 'POSITIVE_COMPONENT_RETAIN_MODEL_GATE_PENDING'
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
    text = text.replace('LIE_DIAG_SSM_GROUP8', 'LIE_DIAG_SSM_GROUP8').replace('complete_tile','group8').replace('actual_output_group8','actual_SSM_group8').replace('expected_target_dispatch_counts','expected_target_dispatch_counts')
    text = text.replace('native_iq2_kernel', 'native_kernel').replace('candidate_iq2_kernel', 'candidate_kernel')
    text = text.replace('actual_header_reuse_IQ2', 'actual_output_complete_tile')
    (H / name).write_text(text)
profile = (O / 'profile-review.py').read_text().replace('OutputFullTileKernel','DenseF16SsmGrid8Kernel').replace('complete_tile','group8')
profile = profile.replace('[256,1,1,4096,10,1]','[256,1,1,4096,64,1]')
profile = profile.replace('Original Q8 recurrent output','Original Q8 SSM projection and convolution')
(H / 'profile-review.py').write_text(profile)
(H / 'build-receipt.json').write_bytes((B / 'build-receipt.json').read_bytes())
a = read(E / 'r696-ssm-grid8-preparation/static-audit.json')
names = {role: subprocess.check_output(['c++filt', a['resources'][key]['symbol']], text=True).strip()
         for role, key in [('parent', 'parent'), ('candidate', 'candidate')]}
images = {'parent': a['parent_image'], 'candidate': build['qualified_image']}
assert old['expected_control_2k_counts'][names['parent']] == 36
for key in ['predecessor', 'previous_registry_event', 'previous_registry_sha256',
            'analysis_source_sha256', 'method_checks_sha256', 'native_iq2_kernel',
            'candidate_iq2_kernel', 'native_tail_kernel', 'expected_iq2_dispatch_counts', 'iq2_max_compact_rows']:
    p.pop(key, None)
source = dict(build['source_sha256'])
source.update({name: sha(R / name) for name in [
    'kernels/hip/qwen_flash/f16_projection_body.inc', 'tools/qualification/ssm-grid8-probe.hip',
    'tools/qualification/ssm-grid8-probe.h', 'tools/qualification/ssm-grid8-compose.py',
    'tools/qualification/ssm-grid8-map.h', 'include/lie/qwen_ssm_component.h',
    'include/lie/qwen_ssm_grid.h', 'src/models/qwen_ssm_component.c']})
p.pop('expected_output_dispatch_counts', None)
p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    hypothesis='Only feature-group traversal4to8 in the current SSM M16384/K2560/T2048 body; exact R696/R697 object, original Q8/F16/F32 values, K16 order, LDS colour, global stages and complete convolution/history/tail publication unchanged.',
    isolation='Same executable/path/fatbin; sole LIE_DIAG_SSM_GROUP8 OFF/ON. Exact2048-row eligibility, native AR/tails/other shapes. Two8K diagnostic traces,two warmups,four C1AR PP2048/TG128 ABBA corpus walks.',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-grid8-component-r697-2026-11-01.json',
    base_preparation_receipt=str((H / 'build-receipt.json').relative_to(R)), build_receipt_sha256=sha(H / 'build-receipt.json'),
    base_preparation_validation_sha256=sha(B / 'binding-verification.json'), component_verification_sha256=sha(P / 'publication-verification.json'),
    binary_source_sha256_at_build=build['source_sha256'], current_source_sha256=source, source_sha256=source,
    control_binary_sha256=build['binaries']['captured']['sha256'], candidate_binary_sha256=build['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=build['shared_fatbin_sha256'], hip_fatbin_sha256=build['shared_fatbin_sha256'],
    expected_image={role: dict(bytes=(R / pin['path']).stat().st_size, sha256=pin['sha256']) for role, pin in images.items()},
    loaded_module_audit_scope='Actual complete current native projection module and exact R696/R697 private module in both arms; all37 normal images statically exact, not a full runtime census.',
    loaded_module_audit_sha256=images['candidate']['sha256'], native_kernel=names['parent'], candidate_kernel=names['candidate'],
    expected_target_dispatch_counts=dict(per_chunk=36, chunks_per_profile=4, target_calls_per_profile=144),
    selector='Shared C17 exact2048-row/M16384/K2560/alignment/nonoverlap gate; existing native input/output/error ABI. Same candidate module residency in both eligible arms; no retry.',
    qualification='R69722full arrays/44FP64/3graphs/images/timing;R69814C17/ASan/UBSan/LSan/host-residency tests,14public-CMake refusals,actual public target host builds and three client links;exact saved HIP handle relocation verified. Model launch and rates pending.',
    predecessor_pending=prior['label'], predecessor_pending_plan_sha256=sha(P / 'window-plan.json'),
    predecessor_artifact_hashes=read(P / prior['label'] / 'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=False, private_OFF_module_residency_proven=False, performance_assessed=False)
binding = dict(passed=True, actual_call_chain_verification_sha256=sha(B / 'call-chain.json'), shared_frontends=True, C17_phase_owner=True, all37_selected_GPU_images_exact=True,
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
for key in ['native_kernel', 'candidate_kernel', 'expected_target_dispatch_counts']:
    values[key] = p[key]
lines = scope.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr(values) + '\n']
runner = replace(runner, 'validate_scope', ''.join(lines))
(H / 'window-runner.py').write_text(runner)
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
test = (H / 'test-method.py').read_text().replace("OLD=E/'r677-iq2-header-reuse-model8k'", "OLD=E/'r685-output-complete-tile-model8k'")
test = test.replace('[256,1,1,4096,10,1]', '[256,1,1,4096,64,1]')
(H / 'test-method.py').write_text(test)
freeze = (O / 'freeze-plan.py').read_text().replace("P = H.parent / 'r683-output-fixed-component'", "P = H.parent / 'r697-ssm-grid8-component'")
closed = function((P / 'freeze-plan.py').read_text(), 'closed_predecessor')
closed = closed.replace('==38', '==32')
closed = closed.replace("    assert plan['predecessor_pending']==prior['label']", "    assert strong['artifact_hashes']==plan['predecessor_artifact_hashes']\n    assert plan['predecessor_pending']==prior['label']")
(H / 'freeze-plan.py').write_text(replace(freeze, 'closed_predecessor', closed))
print(json.dumps(dict(passed=True, GPU_used=False, staged_files=len(inputs), same_binary=True, parent='R654', predecessor='R697')))
