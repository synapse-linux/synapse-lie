# SPDX-License-Identifier: MIT
"""Publish the complete R785 comparison after all frozen qualification gates.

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
    assert checks['CPU_only'] and not checks['current_R785_model_results_read'] and not checks['new_model_qualification']
    assert checks['all128_context_rates_and_orders_match'] and checks['all768_samples_accounted']
    for name, digest in checks['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert analysis['postprocessor_sha256'] == sha(H / 'analyze-result.py')
    assert analysis['arithmetic_source_sha256'] == sha(R / 'tools/qualification/model_walk_rates.py')
    assert calls['postprocessor_sha256'] == sha(H / 'per-call-attribution.py')
    assert calls['source_review_sha256'] == sha(root / 'independent-review.json')
    assert verification['strong_sha256'] == sha(root / 'strong-closure.json') == release['strong_closure_sha256']
    assert verification['release_sha256'] == sha(root / 'release.json')
    assert plan['depths'] == list(range(2048, 262145, 2048))
    assert review['actual_early_late_complete_chunk_attention_launches_verified']
    assert review['unchanged_other_dispatch_geometry_verified'] and review['loaded_selected_whole_images_verified']
    assert review['measured_frontiers'] == 512 and review['predeclared_warmup_frontiers'] == 256
    assert calls['actual_target_dispatches_per_arm'] == 1524
    assert calls['early_calls_per_arm'] == 372 and calls['late_calls_per_arm'] == 1152
    assert len(analysis['per_context']) == len(orders['rows']) == 128
    # The policy was tested before this experiment and is not fitted to R785.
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
        finding = 'Full-curve PP is positive in both orders and the aggregate AR guard does not lose in both orders. Retain this small positive for final automatic-normal artifact admission; no normal artifact is promoted by this report.'
        next_step = 'Finalize normal-artifact admission from this complete model evidence and the R784 build gate; preserve native AR/MTP/tails and wide-mask fallback. Do not fit a context cutoff or minimum gain floor.'
    elif choice['retain_PP_positive']:
        finding = 'Full-curve PP is positive in both orders, but aggregate AR loses in both orders. Retain the prefill positive and investigate that guard before normal delivery.'
        next_step = 'Resolve the repeatable AR guard using the retained target/other-stage evidence. Unchanged decode dispatch does not establish unchanged decode timing; do not discard the prefill positive or promote the artifact yet.'
    elif choice['state'] == 'FULL_CONTEXT_MODEL_PP_NEGATIVE':
        finding = 'Full-curve PP loses in both orders. Keep normal R757; preserve the mixed R777 operator scope and every signed model context/order cell.'
        next_step = 'Reconcile target and other-stage deltas before the next distinct candidate. Retain local positive cells as scoped evidence; no unchanged retry or fitted context selector.'
    else:
        finding = 'The full-curve PP evidence has mixed order signs. Preserve the small positive and negative cells without normal promotion or an arbitrary gain floor.'
        next_step = 'Investigate the measured order or operand confound before normal delivery. Keep every context/order sample and the mixed R777 operator result; no unchanged retry or fitted cutoff.'
    result = dict(passed=True, decision=choice, normal_promotion=False,
        selected_normal_build='evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/build/model', normal_default_changed=False,
        actual_model_test=True, shared_C17_model_entry_verified=True, same_binary_OFF_ON=False,
        diagnostic_environment=None, candidate_is_normal_default=True, full_context_tested=True,
        actual_uniform_launches_by_arm=[0, 1524], actual_target_calls_per_profile=1524,
        early_target_calls_per_profile=372, late_target_calls_per_profile=1152,
        native_AR_dispatch_unchanged=True, all_other_prefill_counts_and_geometry_equal=True,
        complete_selected_images_verified=True, complete_runtime_module_census_claimed=False,
        full_normalized_prefill_sequence_equal=calls['full_normalized_prefill_sequence_equal'],
        full_output_ID_streams=768, complete_physical_frontiers=128,
        aggregate=analysis['aggregate'], per_context=analysis['per_context'],
        order_pair_delta_percent=pairs, context_orders=orders['rows'],
        context_order_sign_counts=dict(PP=orders['PP_sign_counts'], AR=orders['AR_sign_counts']),
        measured_frontiers=512, warmup_frontiers=256, diagnostic_frontiers=2,
        mixed_operator_result_retained=True, all768_unprofiled_samples_retained=True,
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
    (R / 'docs/development/validation/qwen-attention-uniform-keys-normal-model256k-r785-2026-11-06.json').write_bytes((H / 'result.json').read_bytes())
    prefix = 'ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785'
    for name, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
        shutil.copyfile(H / name, D / (prefix + '-' + ending))
    table = '\n'.join(f"| {item['context']//1024}K | {item['control']['PP']:.3f} | {item['candidate']['PP']:.3f} | {item['PP_delta_percent']:+.6f}% | {item['control']['AR']:.4f} | {item['candidate']['AR']:.4f} | {item['AR_delta_percent']:+.6f}% |" for item in analysis['per_context'])
    pp, ar = analysis['aggregate']['PP'], analysis['aggregate']['AR']
    text = f'''<!-- SPDX-License-Identifier: MIT -->
# R785: original-Q2 uniform integer attention comparison through 256K

{finding}

All eight model commands,two masked preflights and frozen independent review
exit0. All{verification['artifact_hashes_verified']} hashes,exact saved CPU replay and external retirement pass.
Normal R757 remains selected;MTP optimization stays paused.

| Context | Selected PP tok/s | Uniform PP tok/s | PP change | Selected AR tok/s | Uniform AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}
| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.6f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.6f}% |

Whole-curve PP AB/BA:{pairs['PP']['a']:+.6f}%/{pairs['PP']['b']:+.6f}%.
AR AB/BA:{pairs['AR']['a']:+.6f}%/{pairs['AR']['b']:+.6f}%.
Context/order signs PP:{orders['PP_sign_counts']};AR:{orders['AR_sign_counts']}.

## Protocol and actual selection

Saved normal R757 and R784 executables;automatic shared C17 selection,no private attention environment selector.
Original Qwen Q2,C1 ordinary AR,noMTP,PP2048/chunk2048/TG128,every2048-token
frontier through262144,capacity262273/Yarn2,RAM0/liveOFF/SSD0/restoreauto and
existing temporary snapshot policy. Two256K/TG1 profiles are separate from
two full process warmups and four unprofiled ABBA walks. No historical timing
is reused. All768 full output streams and128 physical prefixes are checked.

Each diagnostic profile reaches12 native dense calls in its first chunk and
1524 sparse attention calls:372 early and1152 late. OFF uses the R757 retained R718 tagged functions;
ON selects the exact R777 uniform-integer-key functions. Other prefill counts/geometry
and ordinary AR counts match. Each arm own exact normal attention image passes both capture roles;
this does not claim a full runtime module census. Bench/server/captured share
the C17 planner and submission. No new precision narrowing,quantization or
model mutation occurs. The earlier bit-exact operator gate and its mixed results remain
[R777 evidence](ATTENTION-UNIFORM-KEYS-R777.md),including the128K identical-mask loss.

Rates use total actual phase tokens divided by summed integer phase times;
they are not means of per-context rates or cumulative prefix-token counts.
All768 raw samples,512 measured cells,128 contexts and both orders remain.
Warmups are excluded only by their predeclared roles. No minimum gain floor,
post-hoc context selector,removed outlier or task-quality claim.

## Complete signed diagnostic attribution

All1524 target ordinal pairs are retained. Target delta{calls['target_delta_ns']}ns;
other kernels{calls['other_kernel_delta_ns']}ns. Kernel/overlap/gap/span deltas
are{calls['signed_interval_deltas_ns']};closure residual0ns. Full normalized
prefill sequence equality:{calls['full_normalized_prefill_sequence_equal']}.
Ordinal pairs do not establish equal tensor pointers. Profile intervals are
not model throughput,physical DRAM transactions or a proven hardware cause.

The independent pure calculator reproduces all128 closed R720 context rates,
all768 samples,both orders and all9 sign combinations,with15 invalid-input
refusals. The exact tested prior comparison policy is reused unchanged. These
CPU checks are separate from R785's actual GPU qualification and final saved
review replay. Frozen workload and reviewer remain unchanged.

CPU/GPU sampled peaks{analysis['CPU_peak_C']:.3f}/{analysis['GPU_peak_C']:.3f}C;CPU bound100C.
Driver{driver['elapsed_s']:.3f}s,one admitted supervisor,no restart. Two external
scans verify owned PID/start/groups absent,KFD empty,unchanged boot/modelstat
and exact receipt/registry links. They precede saved CPU replay;no later live
scan or waived lock action is claimed. Leases=[]/ports=[];no remaining owned
job/waiter/reservation/future grant. No remote build/install/tuning/model hash/
conversion/foreign cleanup or Terminal Bench.

{next_step}

Plan`{result['plan_sha256']}`.
Strong`{result['strong_sha256']}`.
Release`{result['release_sha256']}` at`{result['released_at']}`.

[All768 samples]({prefix}-SAMPLES.csv).
[All128 context/order strata]({prefix}-ORDERS.csv).
[All1524 target interval pairs]({prefix}-PROFILE-CALLS.csv).
[Frozen scope/admission]({prefix}-PLAN.md).
'''
    (D / (prefix + '.md')).write_text(text)
    print(json.dumps(dict(passed=True, decision=choice, aggregate=analysis['aggregate'],
        contexts=128, hashes=verification['artifact_hashes_verified'])), flush=True)


if __name__ == '__main__':
    main()
