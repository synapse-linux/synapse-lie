# SPDX-License-Identifier: MIT
"""Extend the closed R646 same-binary comparison, without rebuilding any object."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
S = E / 'r646-hc-up-panel-model8k'
F = E / 'r641-attention-wave-model256k'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace_function(source, name, replacement):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(True)
    return ''.join(lines[:node.lineno-1]) + replacement.rstrip() + '\n' + ''.join(lines[node.end_lineno:])


assert not (H / 'method-draft.json').exists()
old = read(S / 'window-plan.json')
full = read(F / 'window-plan.json')
assert read(S / 'publication-verification.json')['passed']
assert read(S / 'independent-exact-CPU-replay.json')['passed']
p = json.loads(json.dumps(old))
label = 'lie-hc-up-panel-model256k-20261031-r647'
schema = 'synapse-lie.hc-up-panel-model256k.v1'
for key in ['case_specs', 'case_seconds', 'cases', 'depths', 'expected_event_counts',
            'expected_identity', 'expected_rows_by_point', 'per_command_seconds',
            'profile_depths', 'walk_ctx_max', 'whole_seconds', 'reference_output_contract']:
    p[key] = full[key]
p.update(label=label, schema=schema, method_only_draft=True,
         source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
         hypothesis='Extend the actual R646 original-F16 HC panel gain to every 2048-token frontier through 256K, retaining all per-context and order signs with no fitted cutoff.',
         isolation='Exact R646 executable/path/core/numerical objects, prepared-native versus panel. C1AR/noMTP, PP2048/chunk2048/TG128, capacity262273/Yarn2, RAM0/liveOFF/SSD0, existing auto snapshots. Two256K/TG1 profiles,two full256K warmups,four2K-256K ABBA walks. No benchmark or numerical source changes.',
         binary_or_kernel_rebuilt=False, review_seconds=600,
         prior_short_model_qualification=dict(
             plan_sha256=sha(S / 'window-plan.json'),
             verification_sha256=sha(S / 'verification.json'),
             result_sha256=sha(S / 'model-analysis.json') if (S / 'model-analysis.json').exists() else sha(S / 'publication-verification.json'),
             PP_delta_percent=0.249338033295099, both_orders_and_all8_pairs_positive=True,
             no_reference_timings_reused=True),
         predecessor_pending=old['label'], predecessor_pending_plan_sha256=sha(S / 'window-plan.json'))
p['expected_hc_dispatch_counts']['chunks_per_profile'] = 128
p['qualification']['numerics'] = 'R644 full-array numerics and R646 actual model pass. Require all768 full TG128 native-output streams at 128 physical prefixes, plus two diagnostic outputs, to match retained native witnesses. No task-quality gate.'
p['qualification']['launch'] = '96 GPU packs once/model before first embed in both arms;46deferred+48view per2048chunk,12032targetcalls/fullprofile,zero target calls in ordinary decode. All3complete GPUimages resident in both arms;other geometry/counts exact.'
for key in ['predecessor', 'previous_registry_event', 'previous_registry_sha256',
            'method_checks_sha256', 'analysis_source_sha256']:
    p.pop(key, None)
assert p['staged_sha256']['tokens.json'] == full['staged_sha256']['tokens.json']
short_ref = read(S / 'reference-frontiers.json')
long_ref = read(F / 'reference-frontiers.json')
assert [x['native_output_ids'] for x in short_ref['points']] == [x['native_output_ids'] for x in long_ref['points'][:4]]
assert sha(R / p['local_inputs']['qwen-bench']) == old['control_binary_sha256']
for path, want in p['source_sha256'].items():
    assert sha(R / path) == want, path

names = ['core-case.py', 'walk-review.py', 'storage-inspect.py', 'window_progress.py',
         'created-storage.json', 'window-runner.py', 'review.py', 'launch-window.py',
         'drive-window.py', 'collect.py', 'replay.py', 'external-check.py',
         'hc-inventory.py', 'expected-hc-inventory.json', 'binding.json', 'profile-review.py']
spec_body = 'def expected_specs():\n    return ' + repr(p['case_specs'])
for name in names:
    source = (S / name).read_text().replace(old['label'], label).replace(old['schema'], schema)
    if name in ['window-runner.py', 'review.py']:
        source = replace_function(source, 'expected_specs', spec_body)
    if name == 'review.py':
        source = source.replace('range(2048,8193,2048)', 'range(2048,262145,2048)')
        source = source.replace("p['profile_depths']==[8192]", "p['profile_depths']==[262144]")
        source = source.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8',
                                'actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256')
    if name == 'profile-review.py':
        source = source.replace('type(candidate)is bool and depth==8192',
                                "type(candidate)is bool and depth in plan['profile_depths'] and depth%2048==0\n    count=depth//2048\n    assert count==plan['expected_hc_dispatch_counts']['chunks_per_profile']")
        source = source.replace('len(chunks)==4', 'len(chunks)==count')
        source = source.replace('actual_prefill_chunks=4', 'actual_prefill_chunks=count')
    (H / name).write_text(source)
(H / 'reference-frontiers.json').write_bytes((F / 'reference-frontiers.json').read_bytes())
for name in list(p['local_inputs']):
    if name not in ['qwen-bench', 'tokens.json', 'expected-parent.hsaco', 'expected-candidate.hsaco', 'expected-carry.hsaco']:
        p['local_inputs'][name] = str((H / name).relative_to(R))
p['staged_sha256'] = {n: sha(R / f) for n, f in p['local_inputs'].items()}
p['staged_sizes'] = {n: (R / f).stat().st_size for n, f in p['local_inputs'].items()}
source = (H / 'window-runner.py').read_text()
scope = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
fixed = next(n for n in scope.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
keys = set(ast.literal_eval(fixed.value)) | {'prior_short_model_qualification', 'expected_rows_by_point', 'binary_or_kernel_rebuilt'}
lines = source.splitlines(True)
lines[fixed.lineno-1:fixed.end_lineno] = ['    fixed = ' + repr({k: p[k] for k in sorted(keys)}) + '\n']
(H / 'window-runner.py').write_text(''.join(lines))
for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                  ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[key] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')

# Reuse the exercised protocol rejection tests over the full historical trace.
source = (S / 'test-method.py').read_text()
source = source.replace("oldsource=(E/'r635-q2-code-global32-model8k/window-runner.py')", "oldsource=(E/'r646-hc-up-panel-model8k/window-runner.py')")
source = source.replace("oldh=E/'r635-q2-code-global32-model8k'", "oldh=E/'r641-attention-wave-model256k'")
source = source.replace('retained_actual_8K_walk_reader_passed', 'retained_actual_256K_walk_reader_passed')
source = source.replace("stem='0-profile-control-8192'", "stem='0-profile-control-262144'")
source = source.replace('0<chunk<=4', '0<chunk<=128')
source = source.replace('p,8192)', 'p,262144)')
source = source.replace('==376', '==12032').replace('synthetic_target_calls=376', 'synthetic_target_calls=12032')
(H / 'test-method.py').write_text(source)

# New predecessor is the closed original-model R646, not a component fixture.
source = (S / 'freeze-plan.py').read_text()
source = source.replace('verified R644 closure', 'verified R646 original-model closure')
source = source.replace("P=H.parent/'r644-hc-up-panel-component'", "P=H.parent/'r646-hc-up-panel-model8k'")
source = source.replace('retained_actual_8K_walk_reader_passed', 'retained_actual_256K_walk_reader_passed')
source = source.replace(" and replay['full_array_pairs']==121", '')
source = source.replace('==36', '==174')
source = source.replace('actual_R644_36_artifacts_and_exact_replay_reverified', 'actual_R646_174_artifacts_and_exact_replay_reverified')
source = source.replace("for name,want in strong['artifact_hashes'].items():assert sha(root/name)==want,name", "for name,want in strong['artifact_hashes'].items():assert sha(R/prior['local_inputs'][name]if name=='qwen-bench'else root/name)==want,name")
source = source.replace("H/'freeze-tests-thermal/result.json'", "H/'freeze-tests-thermal-attempt2/result.json'")
(H / 'freeze-plan.py').write_text(source)
source = (S / 'test-freeze.py').read_text()
source = source.replace("live=json.loads((H/'readonly-live.json').read_text());live['model_stat']=live['inventory']['source_stat'];live['hc_inventory']=live.pop('inventory')",
                        "live=json.loads((H/'readonly-live.json').read_text())")
source = source.replace('actual_R644_36_artifacts_and_exact_replay_reverified', 'actual_R646_174_artifacts_and_exact_replay_reverified')
source = source.replace('predecessor_artifacts=36', 'predecessor_artifacts=174')
(H / 'test-freeze.py').write_text(source)
print(json.dumps(dict(prepared=True, GPU_used=False, numerical_or_core_rebuild=False,
                     actual_previous_8K_reference_prefixes_exact=True, full_frontiers=128,
                     target_calls_per_profile=12032, cases=p['cases'], whole_seconds=p['whole_seconds'])))
