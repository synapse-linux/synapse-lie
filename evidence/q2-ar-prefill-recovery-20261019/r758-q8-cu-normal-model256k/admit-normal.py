# SPDX-License-Identifier: MIT
"""Select only already qualified local artifacts; no build, deployment or GPU work."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
x = read(H / 'result.json')
p = read(H / 'window-plan.json')
v = read(H / 'verification.json')
assert x['passed'] and v['passed'] and v['external_passed']
assert x['decision'] == 'POSITIVE_AR_NORMAL_FULL_CONTEXT_ADMISSION_READY'
assert x['integer_time_publication_verified'] and x['external_retirement_passed']
assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert x['aggregate']['AR']['delta_percent'] > 0
assert all(y['AR']['delta_percent'] > 0 for y in x['whole_curve_orders'].values())
assert not all(y['PP']['delta_percent'] < 0 for y in x['whole_curve_orders'].values())
assert len(x['per_context']) == 128 and all(y['AR']['delta_percent'] > 0 for y in x['per_context'])
assert x['all_full128_output_streams_identical'] and x['excluded_samples'] == 0
assert x['normal_automatic_path'] and x['actual_CU_calls_OFF_ON'] == [0, 48]
assert x['diagnostic_environment'] is None and not x['same_binary_OFF_ON']
B = H.parent / 'r757-q8-cu-normal-build-r6'
bp = read(B / 'masked-build-plan.json')
w = B / bp['label'] / 'workspace'
b = read(w / 'build-receipt.json')
assert read(B / 'verification.json')['passed'] and b['passed'] and b['actual_CTests'] == 26
assert b['explicit_shared_C17_call'] and b['automatic_normal_CU_target']
assert b['all38_original_images_exact'] and b['qualified_CU_function_and_metadata_exact']
assert b['runtime_environment_selector'] is False
binaries, archives = {}, {}
for group, target in ((b['binaries'], binaries), (b['archives'], archives)):
    for role, row in group.items():
        path = w / row['path']
        assert sha(path) == row['sha256'], role
        target[role] = dict(path=str(path.relative_to(R)), sha256=row['sha256'])
assert binaries['captured']['path'] == p['local_inputs']['qwen-candidate']
assert binaries['captured']['sha256'] == p['staged_sha256']['qwen-candidate']
out = dict(schema='lie.qwen.q8-cu-normal-artifact-selection.v1', passed=True,
    selected='R757', selected_build=str((w / 'build/model').relative_to(R)),
    normal_selected_artifact_changed=True, state='NORMAL_AR_DELIVERED',
    qualified_candidate_binaries=binaries, qualified_candidate_archives=archives,
    control_retained=True, control_selected='R718', control_build='build/attention-tagged-normal-r718',
    public_bench_server_shared_static_composition_verified=True, live_HTTP_or_task_quality_tested=False,
    actual_automatic_normal_model_GPU_verified=True, normal_contexts_through=262144,
    complete_unprofiled_samples=768, aggregate=x['aggregate'], whole_curve_orders=x['whole_curve_orders'],
    AR_supported_both_orders=True, PP_guard_negative_in_both_orders=False,
    PP_noninferiority_proven=False, PP_unchanged_dispatch=True, all128_AR_context_means_positive=True,
    minimum_gain_threshold=None, post_hoc_context_selector=False, new_quantization=False,
    MTP_optimization_paused=True, new_GPU_work=False, new_build=False,
    internal_artifact_selection_only=True, deployment_performed=False,
    plan_sha256=sha(H / 'window-plan.json'), model_result_sha256=sha(H / 'result.json'),
    build_receipt_sha256=sha(w / 'build-receipt.json'), strong_sha256=x['strong_sha256'],
    release_sha256=x['release_sha256'], future_grant=False, goal_complete=False)
with (H / 'normal-admission.json').open('x') as f:
    json.dump(out, f, indent=2)
    f.write('\n')
(R / 'docs/development/validation/qwen-q8-cu-normal-selection-r758-2026-11-05.json').write_bytes(
    (H / 'normal-admission.json').read_bytes())
print(json.dumps(dict(passed=True, selected='R757', control_retained='R718',
    deployment_performed=False, new_GPU_work=False)))
