# SPDX-License-Identifier: MIT
"""Correct only the current pointers; retain historical positives and failures."""
import copy
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


assert read(H/'publication-verification.json')['passed']
assert read(H/'verification-thermal/result.json')['exit_code'] == 0
path = E/'CURRENT.json'
before_sha = sha(path)
j = read(path)
assert j['latest_release']['label'] == 'lie-q8-compatible-model-build-20261106-r821'
assert j['active_runtime']['label'] == 'lie-q8-compatible-model256k-20261106-r822'
keys = ['selected', 'latest_completed_model_comparison', 'latest_local_qualifier_preparation',
        'priority_direction', 'pending_normal_Q8_model', 'selective_Q8_followup_after_R806']
assert 'historical_summary_fields_before_r823' not in j
old = {key: copy.deepcopy(j.get(key)) for key in keys}
j['historical_summary_fields_before_r823'] = old
j['selected'] = ('NormalR757 remains selected. R780 private uniform-integer-key PP positive is retained;'
                 'later R785 normal full256K gate is PP mixed and not promoted,with original review1 preserved'
                 'and separate corrected CPU review. R822 selective-Q8 original-model comparison is active;'
                 'no new speed or normal selection yet. R718 control retained;MTPoptimization paused.')
j['latest_completed_model_comparison'] = read(H/'model-delivery-reconciliation.json')
j['latest_local_qualifier_preparation'] = dict(label='R821 compatible Q8 model host build', passed=True,
    actual_CTests=13, source='evidence/q2-ar-prefill-recovery-20261019/r821-q8-compatible-model-build/analysis.json',
    all61_original_executor_symbols_preserved=True, numerical_GPU_compilations=0,
    model_benchmark_started=True, model_benchmark_complete=False, model_gate='R822',
    actual_model_route_verified_by_R822_diagnostics=True, normal_artifact_promoted=False)
priority = j['priority_direction']
priority['context_attribution'] = dict(record=str((H/'analysis.json').relative_to(ROOT)),
    sha256=sha(H/'analysis.json'), roles_and_budgets=str((H/'roles-and-source-budgets.json').relative_to(ROOT)),
    role_sha256=sha(H/'roles-and-source-budgets.json'), contexts=128,
    selected_numeric_control='R757', unknown_kernel_names=0,
    independent_interval_oracle=True, physical_bandwidth_or_occupancy_measured=False)
priority['next_distinct_hypothesis'] = ('Existing R822 actual generic-Q8 CU model diagnostic gate passed;complete the current full256K comparison once. '
    'For prefill use R823 current per-context costs and priced source contracts;long-context score/mark growth is distinct from the '
    'short-context routed/dense/HC base. No new prefill kernel or GPU window is admitted by this CPU analysis.')
priority['next_measured_families']['prefill_by_context'] = dict(short_context=['routed experts and preparation','dense Q8/F16 matrix projection','HC projection and mixing'],
    long_context=['attention and indexer','routed experts and preparation','dense Q8/F16 matrix projection','HC projection and mixing'],
    ordering_scope='measured device-time attribution;physical bandwidth/occupancy not established')
priority['queued_prefill_hypothesis']['after'] = 'R810 actual complete operator is closed negative;no unchanged GPU retry. R814 distinct SSM vector epilogue is also closed negative.'
priority['queued_prefill_hypothesis']['next'] = 'After current R822 completes, audit a distinct largest-family source/ISA/priced-work hypothesis using R823;preserve current precision,rank/mask and existing negatives.'
j['pending_normal_Q8_model'] = dict(experiment='R822', state='ACTUAL_MODEL_ROUTE_VERIFIED_FULL_WARMUPS_ABBA_PENDING',
    plan_sha256='3443ca7a2e20282a4006161e57b108f9467d015c35699404fcc0b404826fdadc',
    active_scope='existing same-source R821 pair;no new GPU window', actual_CU_calls_OFF_ON=[0,228],
    target_calls_per_diagnostic=488, performance_assessed=False, normal_artifact_promoted=False)
follow = j['selective_Q8_followup_after_R806']
follow['state'] = 'ACTUAL_R822_MODEL_EAGER_CAPTURE_REPLAY_AND_IMAGES_VERIFIED_FULL_BENCHMARK_PENDING'
follow['model_launch_verified'] = True
follow['model_launch_proof'] = 'evidence/q2-ar-prefill-recovery-20261019/r822-q8-compatible-model256k/profile-pair-live.json'
follow['performance_assessed'] = False
j['selected_prefill_context_costs_r823'] = dict(passed=True, analysis=str((H/'analysis.json').relative_to(ROOT)),
    analysis_sha256=sha(H/'analysis.json'), publication_verification=str((H/'publication-verification.json').relative_to(ROOT)),
    GPU_work=False, normal_selection_changed=False)
# A local analysis must not erase or claim release of the actual current work.
assert j['latest_release']['label'] == 'lie-q8-compatible-model-build-20261106-r821'
assert j['active_runtime']['owned_GPU_work_remaining'] is True
path.write_text(json.dumps(j, indent=2)+'\n')
out = dict(passed=True, previous_CURRENT_sha256=before_sha, updated_CURRENT_sha256=sha(path),
    original_pointer_fields_retained='historical_summary_fields_before_r823',
    changed_current_pointer_fields=keys, current_runtime_preserved='R822', latest_release_preserved='R821',
    new_GPU_work=False, model_or_kernel_source_changed=False, normal_selected='R757', future_grant=False)
(H/'tracking-reconciliation.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out))
