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
report = 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-MODE-MODEL256K-R746.md'
record = 'docs/development/validation/qwen-q8-cu-mode-model256k-r746-2026-11-05.json'
state_path = H.parent/'CURRENT.json'
state = read(state_path)
assert state['selected_build'] == result['selected_normal_build']
if 'historical_latest_model_checkpoint_before_R746' not in state:
    state['historical_latest_model_checkpoint_before_R746'] = {
        k:state.get(k) for k in ('latest_actual_model_result','latest_model_attempt','latest_release',
                                 'latest_CPU_completion_result','latest_completed_block','last_completed_block','current_work')}
compact = {k:v for k,v in result.items() if k != 'complete_signed_profile_ledgers'}
compact.update(label='R746', report=report, record=record,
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
    model_order_results=result['whole_curve_orders'],full_context_decision=result['decision'],
    long_context_performance_measured=True,default_enabled=False)
for key in ('active_window','active_gpu_window','active_CPU_completion_worker','runtime','pending_frozen_scope'):
    state[key] = None
state['owned_gpu_work_remaining'] = state['owned_GPU_work_remaining'] = False
state['latest_completed_block'] = state['last_completed_block'] = (
    'R746 closes original-Q2 C1AR 2K..256K PP2048/TG128:8commands/review/'
    '147hashes/exact CPU replay/integer-time publication/two external scans pass.'
    'All768samples and128context means retained. Decision='+result['decision']+
    ';normalR718 selected,MTPpaused,normal default admission pending.')
state['current_work'] = 'Completed and retained the full R746 256K model comparison;no owned GPU job remains.'
state['next_action'] = state['next'] = result['next']
state['updated_at'] = result['released_at']
state['current_goal_turn_classification'] = 'progress:full R746 model comparison complete;8commands/review/147hashes/exact CPU replay/integer-time publication/two external scans pass;small AR positive retained for normal delivery'
state['latest_CPU_completion_result'] = dict(passed=True,
    replay=str((H/'independent-exact-CPU-replay.json').relative_to(ROOT)),
    publication=str((H/'result.json').relative_to(ROOT)), new_GPU_work=False,
    prior_R745_replay_failure_preserved=True, comparison='Same exact JSON representation as frozen CLI')
state_path.write_text(json.dumps(state,indent=2)+'\n')

provenance_path = ROOT/'third_party/gufo/qwen-q8-cu-mode.json'
provenance = read(provenance_path)
if 'pending_long_context_qualification' in provenance:
    provenance['historical_R746_pending_scope'] = provenance.pop('pending_long_context_qualification')
provenance.update(model_performance_measured=True, model_qualification=record,
    model_qualification_sha256=sha(ROOT/record), model_report=report,
    actual_runtime_caller='R743lie_qualify_q8_cu_mode;R744shared C17 model submit;R745-8K/R746-256K actual captured corpus-walk OFF/ON dispatch verified',
    model_AR_delta_percent=result['aggregate']['AR']['delta_percent'],
    long_context_qualified=result['decision']=='POSITIVE_AR_FULL_CONTEXT_RETAIN_NORMAL_DELIVERY_PENDING',
    long_context_output_streams_verified=True,long_context_performance_measured=True,
    full_context_decision=result['decision'],model_selector_automatic=False,default_enabled=False)
provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True, normal_default_changed=False, actual_model_test=True,
    current_state=str(state_path.relative_to(ROOT)), model_AR=result['aggregate']['AR'])))
