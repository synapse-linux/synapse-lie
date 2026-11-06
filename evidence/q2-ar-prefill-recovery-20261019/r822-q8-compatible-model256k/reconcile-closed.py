# SPDX-License-Identifier: MIT
"""Close tracking only from collected/replayed actual benchmark evidence."""
import copy
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p:json.loads(p.read_bytes())
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H/'window-plan.json')
j = read(H/'result.json')
verified = read(H/'verification.json')
root = H/p['label']
release = read(root/'release.json')
external = read(H/'external-check.json')
assert j['passed'] and verified['passed'] and external['passed']
assert read(H/'independent-exact-CPU-replay.json')['passed']
assert read(H/'completion-driver-result.json')['passed']
assert sha(root/'strong-closure.json') == j['strong_sha256'] == release['strong_closure_sha256']
assert sha(root/'release.json') == j['release_sha256'] == external['release_sha256']
assert release['future_grant'] is False and j['owned_GPU_work_remaining'] is False
assert len(external['scans']) == 2 and all(
    not r['owned_pids'] and not r['kfd'] and not any(r['groups'].values()) for r in external['scans'])
path = H.parent/'CURRENT.json'
before = sha(path)
current = read(path)
closed = dict(label=p['label'], state='CLOSED_ACTUAL_MODEL_ROUTES_FULL256K_ABBA_AND_EXACT_REPLAY_PASSED',
    plan_sha256=j['plan_sha256'], strong_sha256=j['strong_sha256'], release_sha256=j['release_sha256'],
    released_at=j['released_at'], artifact_hashes_verified=j['artifact_hashes_verified'],
    external_retirement_passed=True, actual_model_route_verified=True,
    actual_CU_calls_OFF_ON=[0, 228], target_calls_per_diagnostic=488,
    model_performance_measured=True, aggregate=j['aggregate'], decision=j['decision'],
    keeper=None, server=None, active_commands=[], owned_GPU_work_remaining=False,
    normal_artifact_promoted=False, normal_selected='R757', future_grant=False,
    evidence=str((H/'result.json').relative_to(R)))
fields = ['latest_remote_window', 'latest_window', 'active_runtime', 'active_gpu_window',
          'runtime', 'active_window', 'latest_release']
for key in fields:
    assert current[key]['label'] in (p['label'], p['predecessor']['label']), key
    current[key] = copy.deepcopy(closed)
positive = j['decision'] == 'POSITIVE_AR_BOTH_ORDERS_RETAIN_FOR_NORMAL_DELIVERY'
current['latest_completed_model_comparison'] = dict(
    experiment='R822', evidence=closed['evidence'], original_frozen_review_passed=True,
    exact_saved_CPU_replay=True, actual_CU_launches_verified=True,
    all_samples_retained=768, measured_frontiers=512, decision=j['decision'],
    aggregate=j['aggregate'], whole_curve_orders=j['whole_curve_orders'],
    normal_artifact_promoted=False, normal_selected='R757')
current['pending_normal_Q8_model'] = dict(experiment='R822',
    state='MODEL_POSITIVE_AR_BOTH_ORDERS_NORMAL_DELIVERY_PENDING' if positive else
          'MODEL_COMPLETE_RETAIN_OPERATOR_POSITIVES_NO_NORMAL_PROMOTION',
    plan_sha256=j['plan_sha256'], decision=j['decision'], aggregate=j['aggregate'],
    performance_assessed=True, normal_artifact_promoted=False,
    owned_GPU_work_remaining=False, evidence=closed['evidence'])
current['selected'] = ('Normal R757 remains selected. R822 actual Q8 routes,full256K ABBA,all output arrays,'
    'collection,exact replay and external retirement pass. '+j['decision']+
    '. Every R806 component positive and full R822 context/order evidence remains retained;'
    'no fitted context selector or normal artifact promotion. R785 mixed PP and original failures remain preserved. '
    'MTP optimization paused.')
current['next_action'] = ('Deliver the supported R822 positive ordinary-AR envelope through the shared normal owner;'
    'keep prefill/MTP/native fallbacks and complete source/image identity. The private indexer build method is prepared separately.'
    if positive else 'Keep R757 selected and all component-positive Q8 cells retained;do not rerun unchanged R822. '
    'Freeze the prepared private indexer word build against this actual R822 release,then require complete GPU arrays/graphs/operator timing before model use.')
path.write_text(json.dumps(current, indent=2)+'\n')
out = dict(passed=True, source_result_sha256=sha(H/'result.json'),
    previous_CURRENT_sha256=before, updated_CURRENT_sha256=sha(path),
    closed_aliases=fields, normal_artifact_promoted=False, future_grant=False)
(H/'closed-tracking-reconciliation.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out))
