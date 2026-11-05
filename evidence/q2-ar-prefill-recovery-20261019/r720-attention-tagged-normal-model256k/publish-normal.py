# SPDX-License-Identifier: MIT
"""Publish the complete R720 comparison after all frozen qualification gates.

Reuse the independently tested, unchanged R702 comparison policy. This report
does not change the normal model artifact or select a context cutoff.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    verification, analysis = read(H / 'verification.json'), read(H / 'analysis.json')
    orders, calls = read(H / 'context-orders.json'), read(H / 'per-call-attribution.json')
    review, release = read(root / 'independent-review.json'), read(root / 'release.json')
    driver = read(H / 'actual-window-driver-result.json')
    replay = read(H / 'independent-exact-CPU-replay.json')
    checks = read(H / 'postprocessing-checks.json')
    assert all(item['passed'] for item in (verification, analysis, orders, calls, review, release, replay, checks))
    assert verification['external_passed'] and verification['actual_launch_exit'] == 0
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
    assert checks['CPU_only'] and not checks['current_R720_model_results_read'] and not checks['new_model_qualification']
    assert checks['all128_context_rates_and_orders_match'] and checks['all768_samples_accounted']
    for name, digest in checks['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert analysis['postprocessor_sha256'] == sha(H / 'analyze-normal.py')
    assert analysis['arithmetic_source_sha256'] == sha(R / 'tools/qualification/model_walk_rates.py')
    assert calls['postprocessor_sha256'] == sha(H / 'per-call-attribution.py')
    assert calls['source_review_sha256'] == sha(root / 'independent-review.json')
    assert verification['strong_sha256'] == sha(root / 'strong-closure.json') == release['strong_closure_sha256']
    assert verification['release_sha256'] == sha(root / 'release.json')
    assert plan['depths'] == list(range(2048, 262145, 2048))
    assert review['actual_early_late_compact_tag_attention_launches_verified']
    assert review['unchanged_other_dispatch_geometry_verified'] and review['loaded_selected_whole_images_verified']
    assert review['measured_frontiers'] == 512 and review['predeclared_warmup_frontiers'] == 256
    assert calls['actual_target_dispatches_per_arm'] == 1524
    assert calls['early_calls_per_arm'] == 372 and calls['late_calls_per_arm'] == 1152
    assert len(analysis['per_context']) == len(orders['rows']) == 128
    # The policy was tested before this experiment and is not fitted to R720.
    policy_source = H.parent / 'r702-ssm-group8-model256k/publish-result.py'
    policy_checks = read(policy_source.with_name('postprocessing-decision-checks.json'))
    assert policy_checks['passed'] and policy_checks['new_model_requests'] == 0
    assert policy_checks['tested_source_sha256'] == sha(policy_source)
    spec = importlib.util.spec_from_file_location('qualified_model_decision', policy_source)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    pairs = analysis['whole_curve_pair_delta_percent']
    choice = policy.decision(analysis['aggregate'], pairs)
    if choice['retain_for_normal_delivery']:
        finding = 'Full-curve PP is positive in both orders and the aggregate AR guard does not lose in both orders. The actual automatic normal path meets the model comparison rule. Complete independent publication verification before normal artifact admission; no deployment is performed.'
        next_step = 'After independent publication verification, admit the exact saved R718 bench/server/captured composition. Actual default launch is tested here. Preserve native AR/MTP/tails and wide-mask fallback; no fitted cutoff or gain floor.'
    elif choice['retain_PP_positive']:
        finding = 'Full-curve PP is positive in both orders, but aggregate AR loses in both orders. Retain the prefill positive and investigate that guard before normal delivery.'
        next_step = 'Resolve the repeatable AR guard using the retained target/other-stage evidence. Unchanged decode dispatch does not establish unchanged decode timing; do not discard the prefill positive or promote the artifact yet.'
    elif choice['state'] == 'FULL_CONTEXT_MODEL_PP_NEGATIVE':
        finding = 'Full-curve PP loses in both orders. Keep normal R654; preserve the positive R713 operator scope and every signed model context/order cell.'
        next_step = 'Reconcile target and other-stage deltas before the next distinct candidate. Retain local positive cells as scoped evidence; no unchanged retry or fitted context selector.'
    else:
        finding = 'The full-curve PP evidence has mixed order signs. Preserve every positive and negative cell and retain the candidate for investigation, without normal promotion or an arbitrary gain floor.'
        next_step = 'Investigate the measured order or operand confound before normal delivery. Keep every context/order sample and the R713 operator positive; no unchanged retry or fitted cutoff.'
    result = dict(passed=True, decision=choice, normal_promotion=False,
        selected_normal_build='build/ssm-grid4-normal-r654', normal_default_changed=True,
        actual_model_test=True, shared_C17_model_entry_verified=True, same_binary_OFF_ON=False,
        diagnostic_environment=None, automatic_normal_source=True, full_context_tested=True,
        actual_private_launches_OFF_ON=[0, 1524], actual_target_calls_per_profile=1524,
        early_target_calls_per_profile=372, late_target_calls_per_profile=1152,
        native_AR_dispatch_unchanged=True, all_other_prefill_counts_and_geometry_equal=True,
        complete_selected_images_verified=True, complete_runtime_module_census_claimed=False,
        full_normalized_prefill_sequence_equal=calls['full_normalized_prefill_sequence_equal'],
        full_output_ID_streams=768, complete_physical_frontiers=128,
        aggregate=analysis['aggregate'], per_context=analysis['per_context'],
        order_pair_delta_percent=pairs, context_orders=orders['rows'],
        context_order_sign_counts=dict(PP=orders['PP_sign_counts'], AR=orders['AR_sign_counts']),
        measured_frontiers=512, warmup_frontiers=256, diagnostic_frontiers=2,
        isolated_component_positive_retained=True, all768_unprofiled_samples_retained=True,
        excluded_samples=0, minimum_gain_threshold=None, post_hoc_context_fitting=False,
        quality_assessed=False, MTP_optimization_paused=True,
        signed_profile_target_delta_ns=calls['target_delta_ns'],
        signed_other_kernel_delta_ns=calls['other_kernel_delta_ns'],
        signed_profile_interval_deltas_ns=calls['signed_interval_deltas_ns'],
        signed_profile_closure_residual_ns=0, hardware_cache_or_bandwidth_cause_proven=False,
        artifact_hashes_verified=verification['artifact_hashes_verified'], exact_CPU_replay=True,
        external_retirement_passed=True, plan_sha256=sha(H / 'window-plan.json'),
        strong_sha256=verification['strong_sha256'], release_sha256=verification['release_sha256'],
        released_at=release['released_at'], CPU_peak_C=analysis['CPU_peak_C'], GPU_peak_C=analysis['GPU_peak_C'],
        driver_elapsed_s=driver['elapsed_s'], waived_leases=[], waived_ports=[],
        owned_GPU_work_remaining=False, future_grant=False, goal_complete=False,
        comparison_policy_source_sha256=sha(policy_source), publisher_source_sha256=sha(Path(__file__)), next=next_step)
    (H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    (R / 'docs/development/validation/qwen-attention-tagged-normal-model256k-r720-2026-11-05.json').write_bytes((H / 'result.json').read_bytes())
    prefix = 'ATTENTION-TAGGED-NORMAL-MODEL256K-R720'
    for name, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
        shutil.copyfile(H / name, D / (prefix + '-' + ending))
    table = '\n'.join(f"| {item['context']//1024}K | {item['control']['PP']:.3f} | {item['candidate']['PP']:.3f} | {item['PP_delta_percent']:+.6f}% | {item['control']['AR']:.4f} | {item['candidate']['AR']:.4f} | {item['AR_delta_percent']:+.6f}% |" for item in analysis['per_context'])
    pp, ar = analysis['aggregate']['PP'], analysis['aggregate']['AR']
    text = f"""<!-- SPDX-License-Identifier: MIT -->
# R720: normal automatic attention, complete original-Q2 comparison through256K

{finding}

All eight model commands,two masked preflights,independent review,complete
collection/hash verification,exact saved CPU replay and external retirement
pass. This report records the actual automatic path without an environment
selection override. Normal R654 remains selected pending independent
publication verification and an explicit internal artifact-admission receipt.
MTP optimization remains paused. No deployment or future GPU grant.

| Context | Native PP tok/s | Automatic PP tok/s | PP change | Native AR tok/s | Automatic AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}

Whole-curve PP {pp['control_tps']:.9f} ->{pp['candidate_tps']:.9f} tok/s
({pp['delta_percent']:+.9f}%);ordinary AR {ar['control_tps']:.9f}
->{ar['candidate_tps']:.9f} tok/s({ar['delta_percent']:+.9f}%).
Order deltas PP {pairs['PP']};AR {pairs['AR']}.
Context/order signs PP {orders['PP_sign_counts']};AR {orders['AR_sign_counts']}.
Every local loss,tie,warmup and slow sample remains. Rates are physical tokens
per summed integer phase durations,not means of point rates.

## Exact scope

Saved normal R654 versus automatic normal R718,both through shared C17 core.
Original Qwen Q2,unchanged physical tokens,C1ordinaryAR/noMTP,
PP2048/chunk2048/TG128,all128frontiers2K..256K,capacity262273/Yarn2,
RAM0/liveOFF/SSD0 and unchanged restoreauto/temporary-snapshot policy.
New-suffix PP and TG exclude snapshot transfer,which remains separately
recorded. Full process warmups precede ABBA. All768 full128-ID streams match
the original native oracle. These output checks are not a new task-quality test.

No attention environment variable selects the candidate. Both normal builds
remain exact hash-pinned artifacts. The control's two legacy capture role
names alias one exact native module;the candidate captures distinct native and
compact-tag modules. Actual372early+1152late tagged calls run only in the
candidate. All12first-chunk dense calls stay native;other dispatch counts and
geometries agree. Static all37native images remain unchanged;there is no claim
to a complete runtime inventory of all38candidate modules.

## Separate diagnostic attribution

Profiles are diagnostics,not model throughput. Every target interval,other
kernel delta,gap and overlap remains in the ledger. Target delta
{calls['target_delta_ns']}ns;other-kernel delta {calls['other_kernel_delta_ns']}ns.
Signed intervals {calls['signed_interval_deltas_ns']};closure residual0ns.
Normalized full prefill sequence equal:
{calls['full_normalized_prefill_sequence_equal']}. No physical bandwidth,cache,
clock or general hardware cause is inferred from these profiles.

All{verification['artifact_hashes_verified']} artifact hashes,exact CPU replay
and two external retirement scans pass. Sampled CPU/GPU peaks
{analysis['CPU_peak_C']:.3f}/{analysis['GPU_peak_C']:.3f}C;CPU100C bound.
Driver elapsed{driver['elapsed_s']:.3f}s. These coarse samples are not event-
aligned resource measurements.
Plan `{result['plan_sha256']}`;
strong `{verification['strong_sha256']}`;
release `{verification['release_sha256']}`,at{release['released_at']}.
Owner-waived leases=[]/ports=[];no lock reacquisition or port-scan claim.
No model mutation/hash/conversion,remote build/install/tuning/cleanup.
R719's earlier missing expected-image failure stays failed and is not reused.

Next action:{next_step}

[All768 samples]({prefix}-SAMPLES.csv),
[all256 context/order rows]({prefix}-ORDERS.csv),
[all1524 paired attention intervals]({prefix}-PROFILE-CALLS.csv),
[frozen scope and earlier live checkpoint]({prefix}-PLAN.md).
"""
    (D / (prefix + '.md')).write_text(text)
    print(json.dumps(dict(passed=True, decision=choice, normal_promotion=False, contexts=128)), flush=True)


if __name__ == '__main__':
    main()
