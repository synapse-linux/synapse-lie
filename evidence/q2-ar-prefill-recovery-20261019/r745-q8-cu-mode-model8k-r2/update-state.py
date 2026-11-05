# SPDX-License-Identifier: MIT
"""Reconcile the existing current checkpoint with the closed model window."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H/'window-plan.json')
result = read(H/'result.json')
assert result['passed'] and result['integer_time_publication_verified']
assert result['exact_CPU_replay'] and result['external_retirement_passed']
report = 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-MODE-MODEL8K-R745.md'
record = 'docs/development/validation/qwen-q8-cu-mode-model8k-r745-2026-11-05.json'
state_path = H.parent/'CURRENT.json'
state = read(state_path)
assert state['selected_build'] == result['selected_normal_build']
state['historical_latest_model_checkpoint_before_R745'] = {
    k:state.get(k) for k in ('latest_actual_model_result','latest_model_attempt','latest_release',
                             'latest_CPU_completion_result','latest_completed_block','last_completed_block','current_work')}
compact = {k:v for k,v in result.items() if k != 'complete_signed_profile_ledgers'}
compact.update(label='R745-r2', report=report, record=record,
               source_result=str((H/'result.json').relative_to(ROOT)), source_result_sha256=sha(H/'result.json'))
for name in ('latest_actual_model_result','latest_model_qualification','latest_model_attempt'):
    state[name] = compact
state['latest_release'] = dict(label=p['label'], plan_sha256=result['plan_sha256'],
    strong_sha256=result['strong_sha256'], release_sha256=result['release_sha256'],
    released_at=result['released_at'], passed=True, retirement_passed=True,
    actual_launch_exit=0, GPU_used=True, leases=[], ports=[], lease_policy=p['lease_policy'],
    external_scans=2, future_grant=False, verification=str((H/'verification.json').relative_to(ROOT)))
state['latest_actual_release'] = state['latest_release']
state['latest_q8_cu_mode_result'].update(model_performance_measured=True,
    model_result=record, model_report=report, model_aggregate=result['aggregate'],
    model_order_results=result['whole_curve_orders'], default_enabled=False)
for key in ('active_window','active_gpu_window','active_CPU_completion_worker','runtime','pending_frozen_scope'):
    state[key] = None
state['owned_gpu_work_remaining'] = state['owned_GPU_work_remaining'] = False
state['latest_completed_block'] = state['last_completed_block'] = (
    'R745-r2 closes original-Q2 C1AR 2K..8K PP2048/TG128:8commands/review/147hashes/'
    'exact CPU replay/integer-time publication/two external scans pass. AR+0.074536%,'
    'both whole-curve orders positive;all24samples/local losses retained. Long-context/'
    'default gate pending, normalR718 selected, MTPpaused.')
state['current_work'] = 'Completed and retained the R745-r2 small positive model comparison; no GPU job remains.'
state['next_action'] = state['next'] = result['next']
state['updated_at'] = result['released_at']
state['latest_CPU_completion_result'] = dict(passed=True,
    replay=str((H/'independent-exact-CPU-replay.json').relative_to(ROOT)),
    publication=str((H/'result.json').relative_to(ROOT)), new_GPU_work=False,
    original_replay_failure_preserved=True, comparison='Same exact JSON representation as frozen CLI')
state_path.write_text(json.dumps(state,indent=2)+'\n')

provenance_path = ROOT/'third_party/gufo/qwen-q8-cu-mode.json'
provenance = read(provenance_path)
provenance.update(model_performance_measured=True, model_qualification=record,
    model_qualification_sha256=sha(ROOT/record), model_report=report,
    actual_runtime_caller='R743lie_qualify_q8_cu_mode;R744shared C17 model submit;R745-r2 actual captured corpus-walk OFF/ON dispatch verified',
    model_AR_delta_percent=result['aggregate']['AR']['delta_percent'],
    long_context_qualified=False, model_selector_automatic=False, default_enabled=False)
provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True, normal_default_changed=False, actual_model_test=True,
    current_state=str(state_path.relative_to(ROOT)), model_AR=result['aggregate']['AR'])))
