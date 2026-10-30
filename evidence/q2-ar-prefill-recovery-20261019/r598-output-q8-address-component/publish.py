# SPDX-License-Identifier: MIT
"""Publish the closed component result without rerunning or editing its scope."""
import base64
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

H = Path(__file__).resolve().parent
W = H.parents[2]
R = H / 'lie-output-q8-address-20261030-r598'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


plan = read(H / 'window-plan.json')
plan_sha = sha(H / 'window-plan.json')
assert plan_sha == '23a7edb94a41432645cbb1df8a5e0ae7fe4746de22834e73b72d9b0e58c380a8'
assert sha(R / 'plan.json') == plan_sha
for name, want in plan['source_sha256'].items():
    assert sha(W / name) == want, name
for name, path in plan['local_inputs'].items():
    assert sha(W / path) == plan['staged_sha256'][name], name
assert sha(H / 'window-runner.py') == plan['runner_source_sha256']
assert sha(H / 'external-check.py') == plan['external_checker_sha256']
strong = read(R / 'strong-closure.json')
release = read(R / 'release.json')
verification = read(H / 'verification.json')
external = read(H / 'external-check.json')
replay = read(H / 'remote-full-array-replay.json')
review = read(R / 'independent-review.json')
assert strong['passed'] and release['passed'] and verification['passed']
assert strong['independent_review_exit_code'] == 0
assert release['strong_closure_sha256'] == sha(R / 'strong-closure.json')
assert verification['strong_sha256'] == sha(R / 'strong-closure.json')
assert verification['release_sha256'] == sha(R / 'release.json')
assert len(strong['artifact_hashes']) == verification['artifact_hashes_verified'] == 52
local_count = 0
for name, want in strong['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(R / name) == want, name
        local_count += 1
assert local_count == verification['local_artifact_hashes_verified'] == 50
assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
assert replay['artifact_hashes_reverified_after_replay']
assert replay['identical_to_frozen_review'] and replay['full_array_cpu_replay'] == review
assert not replay['GPU_used'] and not review['model_inference']
for name in ['remote-full-array-replay-exit.json', 'external-check-exit.json']:
    assert read(H / name)['actual_exit_code'] == 0
assert external['passed'] and len(external['scans']) == 2
for scan in external['scans']:
    assert not scan['kfd'] and not scan['owned_pids']
    assert all(not pids for pids in scan['groups'].values())
assert external['registry_tail']['receipt_sha256'] == sha(R / 'release.json')
assert review['full_array_pairs'] == 84 and review['encoded_FP64_witnesses'] == 1344
timing = review['case_results']['numerical']['timing']
assert len(timing['pairs']) == 14 and timing['measured_pairs'] == 12
assert timing['faster_pairs'] == 6
with (H / 'TIMINGS.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(timing['pairs'][0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(timing['pairs'])
observations = []
for path in R.glob('*.observations.json'):
    observations.extend(read(path))
cpu = max(x['sensors'].get('k10temp/temp1_input', 0) for x in observations) / 1000
gpu = max(x['sensors'].get('amdgpu/temp1_input', 0) for x in observations) / 1000
assert cpu <= 100
current_path = W / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
current = read(current_path)
assert current['selected_normal_build']['build_root'] == 'build/q2-ssm-q8-buffer-normal-r584'
for value in current['selected_normal_build']['binaries'].values():
    assert sha(W / value['path']) == value['sha256']
correction = read(H / 'collection-invocation-correction.json')
assert not correction['frozen_collector_executed']
assert correction['frozen_collector_retained_unchanged']
assert sha(H / 'collect.py') == correction['frozen_collector_sha256']
assert sha(H / 'collect-r598.py') == correction['corrected_collector_sha256']
result = dict(
    schema='lie.qwen.output-q8-address.component.v1', passed=True,
    label=plan['label'], plan_sha256=plan_sha,
    admission=read(R / 'admission.json'), released_at=release['released_at'],
    strong_sha256=sha(R / 'strong-closure.json'), release_sha256=sha(R / 'release.json'),
    method_negative_controls=len(read(H / 'method-checks.json')['negative_controls']),
    invalid_fresh_states_rejected=len(read(H / 'freeze-checks.json')['invalid_fresh_states_rejected']),
    commands_actual_exit_codes=[0, 0], masked_preflights_actual_exit_codes=[0, 0],
    frozen_review_actual_exit_code=0, saved_full_array_CPU_replay_actual_exit_code=0,
    actual_driver=read(H / 'actual-window-driver-result.json'),
    numerical=review, artifact_hashes_verified=52, locally_collected_hashes_verified=50,
    raw_arrays_retained_remote=replay['raw_arrays_paths'],
    compressed_raw_arrays_bytes=replay['raw_arrays_bytes'],
    raw_arrays_collected_locally=False, arrays_uncompressed_bytes=plan['array_archive_uncompressed_bytes'],
    complete_operator_timing=timing, CPU_peak_C=cpu, GPU_peak_C=gpu, CPU_limit_C=100,
    external_two_scans_pass=True, external_scans_before_saved_CPU_replay=True,
    extra_post_replay_scan_claimed=False, leases=[], lease_policy='owner-waived-five-fds', ports=[],
    collection_invocation_correction=correction,
    source_sha256=plan['source_sha256'],
    frozen_inputs_unchanged=True, selected_R584_artifact_hashes_verified=True,
    operator_performance_assessed=True, model_performance_assessed=False, quality_assessed=False,
    normal_default_changed=False, model_selected=False, MTP_optimization_paused=True, future_grant=False,
    decision='Retain small aggregate positive for one actual shared-model gate; order-dependent component result is not a stable speedup or default admission.',
    next='Prepare shared C17 exact N2048/M2560/K6144 prefill caller and matched same-composition OFF/ON model clients; no unchanged component retry.',
    previous_goal_turn_classification='no progress: read-only status reconciliation; completed R598 was not yet published',
    current_goal_turn_classification='progress: independently verified publication, authoritative state and checklist reconciliation',
)
save(H / 'result.json', result)
receipt = W / 'docs/development/validation/qwen-output-q8-address-component-2026-10-30.json'
save(receipt, result)
release_record = dict(label=plan['label'], plan_sha256=plan_sha,
    strong_sha256=result['strong_sha256'], release_sha256=result['release_sha256'],
    released_at=release['released_at'], passed=True, external_passed=True,
    external_result_file=str((H / 'external-check.json').relative_to(W)))
if current['latest_release']['label'] != plan['label']:
    current.setdefault('previous_latest_actual_release_R593', current['latest_release'])
for key in ['latest_release', 'latest_remote_window']:
    current[key] = release_record
current['latest_window'] = {**release_record, 'status': 'CLOSED_NUMERICAL_PASS_ORDER_DEPENDENT_COMPONENT_SIGNAL'}
current['r598'] = dict(receipt=str(receipt.relative_to(W)), sha256=sha(receipt),
    GPU_numerics_qualified=True, operator_timing=timing,
    normal_default_changed=False, actual_model_gate_pending=True)
for key in ['latest_completed_block', 'last_completed_block']:
    current[key] = 'R598 actual Q8 output transport/full numerics/graph/image/operator scope closed; 52 hashes/exact saved CPU replay/two external scans pass; order-dependent timing retained'
for key in ['next', 'next_action', 'next_available_safe_action', 'current_work']:
    current[key] = result['next']
for key in ['active_runtime', 'active_gpu_window']:
    current[key] = None
current['owned_gpu_work_remaining'] = False
current['goal_complete'] = current['goal_achieved'] = False
current['previous_goal_turn_classification'] = result['previous_goal_turn_classification']
current['current_goal_turn_classification'] = result['current_goal_turn_classification']
current['updated_at'] = datetime.now(timezone.utc).isoformat()
save(current_path, current)
provenance_path = W / 'third_party/gufo/qwen-output-q8-address.json'
provenance = read(provenance_path)
provenance['GPU_qualified'] = True
provenance['GPU_qualification_scope'] = 'Synthetic raw/full numerical output, graph/image and complete-operator timing; no model admission'
provenance['component_qualification'] = dict(receipt=str(receipt.relative_to(W)), sha256=sha(receipt),
    model_selected=False, stable_performance_gain_established=False)
save(provenance_path, provenance)
# Exact frozen bytes stay local; whitespace-bearing files use a reversible Git record.
inventory = []
for path in sorted(H.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix in ['.gz', '.hsaco', '.pyc']:
        continue
    if path.name in ['fixture-numerical', 'fixture-raw', 'retained-inventory.json']:
        continue
    if path.stat().st_size > 200000:
        continue
    payload = path.read_bytes()
    retained = path
    if any(line.rstrip(b'\r\n').endswith((b' ', b'\t')) for line in payload.splitlines(keepends=True)):
        retained = path.with_name(path.name + '.raw.json')
        save(retained, dict(original=str(path.relative_to(H)), sha256=sha(path), bytes=len(payload),
                            encoding='base64', data=base64.b64encode(payload).decode('ascii')))
    inventory.append(dict(original=str(path.relative_to(H)), sha256=sha(path),
                          retained=str(retained.relative_to(H)), retained_sha256=sha(retained)))
save(H / 'retained-inventory.json', dict(files=inventory, raw_large_arrays_retained_remotely=True,
     archive_metadata_sha256=sha(H / 'metadata.tar.gz'), frozen_scope_unchanged=True))
print(json.dumps(dict(passed=True, CPU_peak_C=cpu, GPU_peak_C=gpu,
    complete_operator_latency_delta_percent=timing['latency_delta_percent'],
    selected='R584', receipt=str(receipt.relative_to(W)), retained_files=len(inventory))))
