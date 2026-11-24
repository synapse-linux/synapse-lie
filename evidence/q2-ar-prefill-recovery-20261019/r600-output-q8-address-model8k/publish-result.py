# SPDX-License-Identifier: MIT
"""Publish the completed same-binary Q8 model measurement, including counterevidence."""
import base64
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


p = read(H / 'window-plan.json')
r = H / p['label']
want = sha(H / 'window-plan.json')
assert want == '97bbc0b198d83550434cd681eb52e8518910c3bd95c260fb8e0338f64473226b'
for name, digest in p['analysis_source_sha256'].items():
    assert sha(R / name) == digest, name
for name, digest in p['source_sha256'].items():
    assert sha(R / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
analysis = read(H / 'analysis.json')
verification = read(H / 'verification.json')
replay = read(H / 'independent-exact-CPU-replay.json')
review = read(r / 'independent-review.json')
external = read(H / 'external-check.json')
strong = read(r / 'strong-closure.json')
release = read(r / 'release.json')
driver = read(H / 'actual-window-driver-result.json')
assert all(v['passed'] for v in [analysis, verification, replay, review, external, strong, release])
assert driver['actual_child_exit_code'] == verification['actual_launch_exit'] == 0
assert len(strong['commands']) == 8 and all(x['actual_exit_code'] == 0 for x in strong['commands'])
assert strong['independent_review_exit_code'] == 0
assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified'] == verification['artifact_hashes_verified'] == len(strong['artifact_hashes']) == 148
assert len(external['scans']) == 2
assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in external['scans'])
assert sha(r / 'release.json') == verification['release_sha256'] == external['release_sha256']
assert sha(r / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
assert release['future_grant'] is False
assert p['same_binary'] and p['same_executable_path']
assert p['control_binary_sha256'] == p['candidate_binary_sha256']
assert analysis['aggregate']['PP']['delta_percent'] > 0
assert all(x['PP_delta_percent'] > 0 for x in analysis['per_context'])
assert sum(x['PP_positive_pairs'] for x in analysis['per_context']) == 7
assert analysis['whole_curve_pair_delta_percent']['PP']['a'] < 0
assert analysis['whole_curve_pair_delta_percent']['PP']['b'] > 0
assert analysis['whole_curve_pair_delta_percent']['AR']['a'] > 0
assert analysis['whole_curve_pair_delta_percent']['AR']['b'] < 0
decision = dict(
    small_PP_positive_retained=True, arbitrary_gain_floor=None,
    all_four_context_PP_means_positive=True, favorable_PP_pairs=7, PP_pairs=8,
    PP_whole_curve_order_pairs=analysis['whole_curve_pair_delta_percent']['PP'],
    ordinary_AR_dispatch_changed=False, all_full_output_IDs_equal=True,
    ordinary_AR_pair_changes=analysis['whole_curve_pair_delta_percent']['AR'],
    strict_AR_noninferiority_proven=False, causal_AR_regression_established=False,
    unchanged_2K_to_8K_retry_planned=False, context_cutoff_fitted_post_hoc=False,
    normal_default_promoted=False, selected_normal='R584',
    reason='Retain measured +0.191332% PP, all context means positive and7/8 favorable pairs; whole-curve AB pair is -0.007356%. AR mean is -0.034683% with opposite pair signs. Long-context and normal-delivery/AR acceptance remain open.',
    next='Qualify the retained same-binary Q8 prefill candidate over the full256K context curve, preserving the native control and explicit unchanged AR guard, before automatic normal delivery. No MTP or unchanged short/component retry.',
)
save(H / 'decision.json', decision)
result = dict(analysis, schema='lie.qwen.output-q8-address.model8k.v1', label=p['label'],
    decision=decision, actual_GPU_launch_verified=True, actual_buffer32_calls=144,
    operator_numerical_lineage='R598; exact complete27-function module reused by R599',
    source_sha256=p['source_sha256'], source_commit=p['source_commit'],
    private_products_same_binary=True, private_products_same_executable_path=True,
    admission=read(r / 'admission.json'), released_at=release['released_at'],
    strong_sha256=verification['strong_sha256'], release_sha256=verification['release_sha256'],
    artifact_hashes_verified=148, exact_saved_CPU_replay=True, external_two_scans_pass=True,
    external_scans_precede_CPU_replay=True, extra_post_replay_scan_claimed=False,
    actual_driver=driver, method_negative_controls=205, invalid_fresh_states_rejected=21,
    preflight_actual_exits=read(r / 'admission.json')['preflight_exits'],
    command_actual_exits=strong['commands'], frozen_review_actual_exit_code=0,
    MTP_optimization_paused=True, leases=[], lease_policy='owner-waived-five-fds', ports=[],
    normal_default_changed=False, no_model_payload_hash=True, no_new_precision_narrowing=True,
    task_quality_assessed=False, ordinary_AR_noninferiority_proven=False,
    reference_frontier_IDs_reused=True, reference_timings_reused=False,
    initial_local_prepare_exit_code=1, initial_local_method_exit_code=1,
    initial_errors='Local else300 syntax typo before execution; malformed depth-refusal fixture became a no-op after16K-to8K adaptation. Both corrected before SSH/admission; raw sources and actual exits retained.',
    future_grant=False)
save(H / 'result.json', result)
receipt = R / 'docs/development/validation/qwen-output-q8-address-model8k-2026-10-30.json'
save(receipt, result)
current_path = R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
current = read(current_path)
if current['latest_release']['label'] != p['label']:
    current.setdefault('previous_latest_actual_release_R598', current['latest_release'])
latest = dict(label=p['label'], plan_sha256=want, strong_sha256=verification['strong_sha256'],
    release_sha256=verification['release_sha256'], released_at=release['released_at'],
    passed=True, external_passed=True, external_result_file=str((H/'external-check.json').relative_to(R)))
current['latest_release'] = current['latest_remote_window'] = latest
current['latest_window'] = dict(latest, status='CLOSED_PRIVATE_MODEL_NUMERICS_PASS_SMALL_PP_POSITIVE_RETAINED_AR_LONG_SCOPE_OPEN')
current['r600'] = dict(receipt=str(receipt.relative_to(R)), sha256=sha(receipt),
    aggregate=analysis['aggregate'], decision=decision, same_binary=True, status='CLOSED_VERIFIED')
for name in ['latest_completed_block', 'last_completed_block']:
    current[name] = 'R600 same-binary actual-model8K gate closed;148hashes/exact CPU replay/external2scans pass;small PP+0.191332% retained,opposing AR order signs,normal/long admission open'
for name in ['next', 'next_action', 'next_available_safe_action', 'current_work']:
    current[name] = decision['next']
current['active_runtime'] = current['active_gpu_window'] = None
current['owned_gpu_work_remaining'] = False
current['goal_complete'] = current['goal_achieved'] = False
current['latest_diagnostic_C1_AR_points_R600'] = dict(receipt=str(receipt.relative_to(R)),
    selected=False, points=analysis['per_context'], same_binary=True,
    geometry='PP2048/chunk2048/TG128 C1AR,noMTP,RAM0/liveOFF/SSD0,capacity262273')
current['current_goal_turn_classification'] = 'progress: actual R600 model comparison completed, exact replay and result analysis/retention decision verified'
save(current_path, current)
prov_path = R / 'third_party/gufo/qwen-output-q8-address.json'
prov = read(prov_path)
prov['private_original_model_qualification'] = dict(receipt=str(receipt.relative_to(R)), sha256=sha(receipt),
    actual_model_launch_verified=True, model_selected=False, small_PP_positive_retained=True,
    strict_AR_noninferiority_proven=False, context_curve_qualified_through=8192)
save(prov_path, prov)
rows = ['| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for point in analysis['per_context']:
    rows.append('| {}K | {:.3f} | {:.3f} | {:+.4f}% | {:.5f} | {:.5f} | {:+.4f}% |'.format(
        point['context']//1024, point['control']['PP'], point['candidate']['PP'], point['PP_delta_percent'],
        point['control']['AR'], point['candidate']['AR'], point['AR_delta_percent']))
(H / 'TABLE.md').write_text('\n'.join(rows) + '\n')
inventory = []
for path in sorted(H.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix in ['.hsaco', '.o', '.gz', '.zst', '.pyc']:
        continue
    if path.name in ['retained-inventory.json', 'qwen-control', 'qwen-candidate'] or path.stat().st_size > 250000:
        continue
    data = path.read_bytes()
    retained = path
    if any(line.rstrip(b'\r\n').endswith((b' ', b'\t')) for line in data.splitlines(keepends=True)):
        retained = path.with_name(path.name + '.raw.json')
        save(retained, dict(original=str(path.relative_to(H)), sha256=sha(path), bytes=len(data),
             encoding='base64', data=base64.b64encode(data).decode('ascii')))
    inventory.append(dict(original=str(path.relative_to(H)), sha256=sha(path),
                          retained=str(retained.relative_to(H)), retained_sha256=sha(retained)))
save(H / 'retained-inventory.json', dict(files=inventory, large_images_traces_and_qualified_binaries_retained_locally=True,
    complete_collected_archive_sha256=sha(H/'collected.tar.zst'), all148artifact_hashes_verified=True))
print(json.dumps(dict(passed=True, selected='R584', PP=analysis['aggregate']['PP'],
    AR=analysis['aggregate']['AR'], receipt=str(receipt.relative_to(R)), GPU_window_closed=True)))
