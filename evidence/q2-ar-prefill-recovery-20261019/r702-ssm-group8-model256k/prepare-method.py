# SPDX-License-Identifier: MIT
"""Extend the qualified shared-model group8 comparison, without a new build."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r701-ssm-group8-model8k'
F = E / 'r653-ssm-grid4-fixed-model256k'
LABEL = 'lie-ssm-group8-model256k-20261101-r702'
SCHEMA = 'synapse-lie.ssm-group8-model256k.v1'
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
old = read(O / 'window-plan.json')
result = read(O / 'result.json')
assert read(O / 'publication-verification.json')['passed']
assert read(O / 'independent-exact-CPU-replay.json')['saved_artifact_hashes_reverified_after_replay']
assert result['decision'] == 'POSITIVE_MODEL_RETAIN_FULL_CONTEXT_GATE_PENDING'
assert result['aggregate']['PP']['delta_percent'] > 0
assert all(x > 0 for x in result['order_pair_delta_percent']['PP'].values())
for name, path in old['local_inputs'].items():
    assert sha(R / path) == old['staged_sha256'][name], name
for name, want in old['source_sha256'].items():
    assert sha(R / name) == want, name

# Reuse only a hash-bound output/prompt regression oracle, never old timings.
full = read(F / 'window-plan.json')
assert read(F / 'publication-verification.json')['passed']
assert read(F / 'independent-exact-CPU-replay.json')['passed']
prior_strong = read(F / full['label'] / 'strong-closure.json')
assert sha(F / 'reference-frontiers.json') == prior_strong['artifact_hashes']['reference-frontiers.json']
assert old['staged_sha256']['tokens.json'] == full['staged_sha256']['tokens.json']
reference = read(F / 'reference-frontiers.json')
short = read(O / 'reference-frontiers.json')
assert [x['native_output_ids'] for x in reference['points'][:4]] == [x['native_output_ids'] for x in short['points']]
assert [x['context'] for x in reference['points']] == list(range(2048, 262145, 2048))
assert all(len(x['native_output_ids']) == 128 for x in reference['points'])
p = copy.deepcopy(old)
for spec in p['case_specs']:
    spec['maximum'] = 262144
    if spec['profiled']:
        spec['start'] = 262144
        spec['name'] = spec['name'].replace('8192', '262144')
for name in ['predecessor', 'previous_registry_event', 'previous_registry_sha256',
             'analysis_source_sha256', 'method_checks_sha256']:
    p.pop(name, None)
p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    binary_or_kernel_rebuilt=False, numerical_GPU_objects_recompiled=False,
    depths=list(range(2048, 262145, 2048)), walk_ctx_max=262144, profile_depths=[262144],
    cases=[s['name'] for s in p['case_specs']], expected_rows_by_point=[2048] * 128,
    expected_target_dispatch_counts=dict(per_chunk=36, chunks_per_profile=128, target_calls_per_profile=4608),
    case_seconds={s['name']: 900 if s['profiled'] else 1500 for s in p['case_specs']},
    per_command_seconds=1500, whole_seconds=12000, review_seconds=600,
    hypothesis='Qualify current group4-to-group8 SSM ownership through all128 physical frontiers. Exact R700/R701 saved executable, original Q8/F16/F32 arithmetic; no new kernel or context-fitted selector.',
    isolation='Same saved binary/path/fatbin, sole LIE_DIAG_SSM_GROUP8 OFF/ON; two256K TG1 traces, two complete process warmups, four2K..256K C1 AR ABBA walks; PP2048/chunk2048/TG128, same IDs/capacity/Yarn2/cache/checkpoint protocol.',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-group8-model8k-r701-2026-11-01.json',
    prior_short_model_qualification=dict(receipt_sha256=sha(R / 'docs/development/validation/qwen-ssm-group8-model8k-r701-2026-11-01.json'),
        PP_delta_percent=result['aggregate']['PP']['delta_percent'],
        both_whole_curve_PP_orders_positive=True, all_context_order_PP_pairs_positive=False,
        strict_AR_noninferiority_proven=False, unchanged_AR_dispatch=True),
    reference_output_contract='All128 complete greedy output-ID vectors; first4 match R701. Current control warmup independently establishes every frontier and other arms must match. No historical timing reuse.',
    predecessor_pending=old['label'], predecessor_pending_plan_sha256=sha(O / 'window-plan.json'),
    predecessor_artifact_hashes=read(O / old['label'] / 'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=False,
    qualification='R697 complete operator arrays/FP64/graphs and R701 actual shared-model selection/images/outputs/147hashes/exact replay. Require all768 full output streams,128 physical prefixes and4608 target calls per profile; no skipped late frontier.')
p['expected_identity'].update(ctx_max=262144, frontier_count=128)
for key in ['input', 'job', 'sample', 'walk_point']:
    p['expected_event_counts'][key] = 128
specbody = 'def expected_specs():\n return ' + repr(p['case_specs'])
for name in ['core-case.py', 'walk-review.py', 'profile-review.py', 'review.py', 'storage-inspect.py',
             'window_progress.py', 'created-storage.json', 'binding.json', 'launch-window.py',
             'drive-window.py', 'replay.py', 'collect.py', 'external-check.py', 'window-runner.py',
             'test-method.py', 'test-freeze.py']:
    text = (O / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
    if name in ['review.py', 'window-runner.py']:
        text = replace(text, 'expected_specs', specbody)
    if name == 'review.py':
        text = text.replace('range(2048,8193,2048)', 'range(2048,262145,2048)')
        text = text.replace("p['profile_depths']==[8192]", "p['profile_depths']==[262144]")
        text = text.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8',
                            'actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256')
    if name == 'profile-review.py':
        text = text.replace('==8192', '==262144').replace('len(chunks)==4', 'len(chunks)==128')
        text = text.replace('actual_prefill_chunks=4', 'actual_prefill_chunks=128').replace('dict(depth=8192,', 'dict(depth=262144,')
    if name == 'test-method.py':
        text = text.replace("assert p['review_seconds']==300", "assert p['review_seconds']==600")
        text = text.replace('ctx_start=8192,ctx_max=8192', 'ctx_start=262144,ctx_max=262144')
        text = text.replace('tokens[:8192]', 'tokens[:262144]')
        text = text.replace('prompt_tokens=8192,prefill_tokens=8192', 'prompt_tokens=262144,prefill_tokens=262144')
        text = text.replace("result['actual_original_model_frontiers']==26", "result['actual_original_model_frontiers']==770")
    (H / name).write_text(text)
(H / 'reference-frontiers.json').write_bytes((F / 'reference-frontiers.json').read_bytes())

inputs = dict(old['local_inputs'])
for name in inputs:
    if (H / name).exists():
        inputs[name] = str((H / name).relative_to(R))
p.update(local_inputs=inputs, staged_sha256={n: sha(R / path) for n, path in inputs.items()},
    staged_sizes={n: (R / path).stat().st_size for n, path in inputs.items()})
runner = (H / 'window-runner.py').read_text()
scope = function(runner, 'validate_scope')
fixed = next(n for n in ast.parse(scope).body[0].body if isinstance(n, ast.Assign) and
             any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
values = {key: p[key] for key in ast.literal_eval(fixed.value)}
for key in ['prior_short_model_qualification', 'reference_output_contract']:
    values[key] = p[key]
lines = scope.splitlines(True)
lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr(values) + '\n']
(H / 'window-runner.py').write_text(replace(runner, 'validate_scope', ''.join(lines)))
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')

freeze = (O / 'freeze-plan.py').read_text().replace("P = H.parent / 'r699-ssm-group8-model8k'", "P = H.parent / 'r701-ssm-group8-model8k'")
assert "P = H.parent / 'r701-ssm-group8-model8k'" in freeze
closed = '''def closed_predecessor(plan):
    prior, verified = read(P/'window-plan.json'), read(P/'verification.json')
    result, replay = read(P/'result.json'), read(P/'independent-exact-CPU-replay.json')
    root = P/prior['label']
    strong, release = read(root/'strong-closure.json'), read(root/'release.json')
    external, driver = read(P/'external-check.json'), read(P/'actual-window-driver-result.json')
    assert verified['passed'] and result['passed'] and replay['saved_review_exactly_reproduced']
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0
    assert not driver['timeout'] and driver['error'] is None
    assert read(P/'publication-verification.json')['passed']
    assert verified['external_passed'] and external['passed']
    assert sha(P/'external-check.py')==prior['external_checker_sha256']==verified['external_checker_sha256']
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']==result['strong_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']==result['release_sha256']
    assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
    assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(prior['cases'])]
    assert strong['observer_error'] is None and not strong.get('error')
    assert not release['future_grant'] and release['lease_policy']=='owner-waived-five-fds'
    assert len(external['scans'])==2
    assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==result['artifact_hashes_verified']==147
    assert strong['artifact_hashes']==plan['predecessor_artifact_hashes']
    for name,want in strong['artifact_hashes'].items():
        assert sha(R/prior['local_inputs'][name] if name=='qwen-bench' else root/name)==want,name
    assert plan['predecessor_pending']==prior['label']
    return prior, verified
'''
(H / 'freeze-plan.py').write_text(replace(freeze, 'closed_predecessor', closed))
print(json.dumps(dict(prepared=True, GPU_used=False, new_binary_or_kernel=False,
    physical_frontiers=128, complete_output_streams=768, target_calls_per_profile=4608,
    previous_goal_turn='progress:06995adc1 host key/selector corrected and actual R701 model ABBA qualified',
    cases=p['cases'], whole_seconds=12000)))
