# SPDX-License-Identifier: MIT
"""Publish the complete qualified curve only after review, replay and release."""
import hashlib
import json
import math
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_text())
def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def decision(aggregate, pairs):
    if set(aggregate) != {'PP', 'AR'} or set(pairs) != {'PP', 'AR'}:
        raise ValueError('Incomplete model phases')
    if any(set(pairs[phase]) != {'a', 'b'} for phase in ['PP', 'AR']):
        raise ValueError('Incomplete model orders')
    values = [aggregate[phase]['delta_percent'] for phase in ['PP', 'AR']]
    values += [pairs[phase][order] for phase in ['PP', 'AR'] for order in ['a', 'b']]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('Invalid model-rate delta')
    pp_positive = aggregate['PP']['delta_percent'] > 0 and all(v > 0 for v in pairs['PP'].values())
    pp_negative = aggregate['PP']['delta_percent'] < 0 and all(v < 0 for v in pairs['PP'].values())
    ar_negative = aggregate['AR']['delta_percent'] < 0 and all(v < 0 for v in pairs['AR'].values())
    if pp_positive:
        state = 'RETAIN_FULL_CONTEXT_PP_POSITIVE'
    elif pp_negative:
        state = 'FULL_CONTEXT_MODEL_PP_NEGATIVE'
    else:
        state = 'FULL_CONTEXT_MODEL_PP_MIXED'
    return dict(state=state, retain_PP_positive=pp_positive,
        AR_guard_negative_both_orders=ar_negative,
        retain_for_normal_delivery=pp_positive and not ar_negative,
        normal_artifact_promoted=False, minimum_gain_threshold=None,
        post_hoc_context_selector=False, all_signed_samples_retained=True)

def main():
    p = read(H / 'window-plan.json')
    r = H / p['label']
    v, a = read(H / 'verification.json'), read(H / 'analysis.json')
    orders, calls = read(H / 'context-orders.json'), read(H / 'per-call-attribution.json')
    review, release = read(r / 'independent-review.json'), read(r / 'release.json')
    driver = read(H / 'actual-window-driver-result.json')
    checks = read(H / 'postprocessing-rate-checks.json')
    policy_checks = read(H / 'postprocessing-decision-checks.json')
    assert v['passed'] and v['external_passed'] and a['passed'] and orders['passed'] and calls['passed']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    assert read(H / 'independent-exact-CPU-replay.json')['passed']
    assert checks['passed'] and checks['actual_R702_qualification'] is False
    assert checks['all128_AB_BA_PP_AR_strata_checked'] and checks['all9_order_sign_pairs_checked']
    assert policy_checks['passed'] and policy_checks['new_model_requests'] == 0
    assert policy_checks['tested_source_sha256'] == sha(Path(__file__))
    for name, want in checks['source_sha256'].items():
        assert sha(H / name) == want, name
    assert review['actual_SSM_group8_launches_verified']
    assert review['measured_frontiers'] == 512 and review['predeclared_warmup_frontiers'] == 256
    assert [x['actual_group8_calls'] for x in review['profiles']] == [0, 4608]
    assert all(x['target_calls'] == 4608 and x['actual_prefill_chunks'] == 128 for x in review['profiles'])
    assert v['strong_sha256'] == sha(r / 'strong-closure.json') == release['strong_closure_sha256']
    assert v['release_sha256'] == sha(r / 'release.json')
    assert p['depths'] == list(range(2048, 262145, 2048))
    assert len(a['per_context']) == len(orders['rows']) == 128
    pp, ar = a['aggregate']['PP'], a['aggregate']['AR']
    pairs = a['whole_curve_pair_delta_percent']
    choice = decision(a['aggregate'], pairs)
    if choice['retain_for_normal_delivery']:
        finding = 'The full-curve prefill comparison is positive in both orders and the predeclared aggregate AR guard does not fail both orders. Retain the small positive for automatic normal-source delivery qualification; the normal artifact has not yet changed.'
        next_step = 'Prepare automatic shared C17 normal delivery of the qualified body, preserving native AR/MTP/tails and unsupported formats; verify its actual default launch and compare the final artifact. No fitted context cutoff or gain floor.'
    elif choice['retain_PP_positive']:
        finding = 'The full-curve prefill comparison is positive in both orders, but the aggregate AR guard is negative in both orders. Retain the prefill positive and investigate the AR cost before normal admission, as required by the frozen plan.'
        next_step = 'Keep the prefill positive; investigate the repeatable AR guard without treating unchanged dispatch as proof of unchanged timing. Preserve all signed cells and do not promote the normal artifact yet.'
    elif choice['state'] == 'FULL_CONTEXT_MODEL_PP_NEGATIVE':
        finding = 'The full-curve model prefill comparison regresses in both orders. Keep normalR654; the positive R697 operator result and any positive context cells remain scoped evidence, not a fitted selector.'
        next_step = 'Keep normalR654 and reconcile the current in-model target/other-stage ledger before another distinct candidate. Preserve the operator positive and full context/order losses; no unchanged retry or permanent algorithm veto.'
    else:
        finding = 'The full-curve model result has mixed order signs. Preserve all positive and negative cells for a focused confirmation, without a minimum gain threshold or normal promotion.'
        next_step = 'Retain the small positive signals and complete context/order evidence. Resolve the measured order/operand confound before automatic normal admission; no fitted selector or discarded slow sample.'
    out = dict(passed=True, decision=choice, normal_promotion=False,
        selected_normal_build='build/ssm-grid4-normal-r654', normal_default_changed=False,
        actual_model_test=True, shared_C17_model_entry_verified=True, same_binary_OFF_ON=True,
        diagnostic_environment='LIE_DIAG_SSM_GROUP8', full_context_tested=True,
        actual_private_launches_OFF_ON=[0, 4608], actual_target_calls_per_profile=4608,
        native_AR_dispatch_unchanged=True, all_other_prefill_counts_and_geometry_equal=True,
        complete_selected_images_verified=True, complete_runtime_module_census_claimed=False,
        full_normalized_prefill_sequence_equal=calls['full_normalized_prefill_sequence_equal'],
        full_output_ID_streams=768, complete_physical_frontiers=128,
        aggregate=a['aggregate'], per_context=a['per_context'],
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
        artifact_hashes_verified=v['artifact_hashes_verified'], exact_CPU_replay=True,
        external_retirement_passed=True, plan_sha256=sha(H / 'window-plan.json'),
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
        released_at=release['released_at'], CPU_peak_C=a['CPU_peak_C'], GPU_peak_C=a['GPU_peak_C'],
        driver_elapsed_s=driver['elapsed_s'], waived_leases=[], waived_ports=[],
        owned_GPU_work_remaining=False, future_grant=False, goal_complete=False, next=next_step)
    (H / 'result.json').write_text(json.dumps(out, indent=2) + '\n')
    (R / 'docs/development/validation/qwen-ssm-group8-model256k-r702-2026-11-01.json').write_bytes((H / 'result.json').read_bytes())
    for source, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
        shutil.copyfile(H / source, D / ('SSM-GROUP8-MODEL256K-R702-' + ending))
    table = '\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.6f}% |" for x in a['per_context'])
    text = f'''<!-- SPDX-License-Identifier: MIT -->
# R702: actual full256K shared-core SSM group8 comparison

{finding}

All eight original-model commands, both masked preflights and independent
review exit0. All {v['artifact_hashes_verified']} artifact hashes, exact saved CPU replay and two
external retirement scans pass. NormalR654 remains selected; MTP paused.

| Context | Group4 PP tok/s | Group8 PP tok/s | PP change | Group4 AR tok/s | Group8 AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}
| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.6f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.6f}% |

Whole-curve PP AB/BA: {pairs['PP']['a']:+.6f}% / {pairs['PP']['b']:+.6f}%.
AR AB/BA: {pairs['AR']['a']:+.6f}% / {pairs['AR']['b']:+.6f}%.
Context/order sign counts PP: {orders['PP_sign_counts']};
AR: {orders['AR_sign_counts']}. Both phases retain every signed cell and tie.
AR is an unchanged-dispatch guard, not an isolated decode optimization.

## Matched full-range protocol

Same saved R700/R701 executable/path/fatbin, sole LIE_DIAG_SSM_GROUP8 OFF/ON.
Two256K/TG1 diagnostic traces are separate from two complete process warmups
and four unprofiled ABBA walks. C1 ordinary AR, PP2048/chunk2048/TG128,
every2048-token frontier through262144,capacity262273/Yarn2,RAM0/liveOFF/SSD0/
restoreauto and temporary checkpoint policy retained. All768 full128-ID
output streams and128 physical prefixes pass. No historical timing is reused.

Each profiled chunk executes36 native group4 target calls in OFF or36 exact
group8 calls in ON:4608 per profile, zero opposite calls and zero target AR
calls. Other prefill counts/geometries and ordinary decode counts match.
Both complete selected loaded images pass; this is not a full runtime module
census. Both arms retain96 HC panel preparation calls and the same600MiB
mirror. Bench/server/captured share C17 submission and unchanged GPU images.
No new numerical build, original-weight change or precision narrowing occurs.

All768 unprofiled samples are preserved, including declared warmups. The512
measured cells determine throughput by total tokens divided by summed integer
phase times, never an average of rates or prefix-token counts. All128 contexts
and both AB/BA strata are published. No minimum gain threshold, fitted context
cutoff or removed outlier. No task-quality or MTP gain is inferred.

## Attribution, independent arithmetic and closure

All4608 target ordinal pairs are retained in the profile CSV. Target delta
{calls['target_delta_ns']}ns; other kernels {calls['other_kernel_delta_ns']}ns.
The signed kernel/overlap/gap/span ledger closes with zero residual. Ordinal
pairing is not a captured tensor pointer. No physical DRAM/cache/occupancy or
cause-specific hardware ceiling is inferred from logical byte budgets.

The full128-row calculator was tested on a separate hash-bound historical
campaign with independent Fraction arithmetic, all9 order-sign combinations,
warmup exclusion and final-frontier mutations. That CPU replay is not new
R702 GPU evidence. Current raw integer samples and both orders are independently
recomputed after publication; frozen benchmark/reviewer bytes remain unchanged.

CPU/GPU sampled peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f}C; CPU bound100C.
Driver elapsed {driver['elapsed_s']:.3f}s, one supervisor and no restart. Two
external scans verify owned PID/start/groups absent,KFD empty,unchanged boot/
modelstat and exact registry/receipt links. They precede saved CPU replay;
no later live scan or waived-lock action is claimed. Leases/ports are empty;
no owned job/waiter/reservation/future grant remains. No remote build/install/
tuning/model hash/conversion/cleanup or Terminal Bench.

{next_step}

Plan `{out['plan_sha256']}`.
Strong `{v['strong_sha256']}`.
Release `{v['release_sha256']}` at `{release['released_at']}`.

[All768 samples](SSM-GROUP8-MODEL256K-R702-SAMPLES.csv).
[All128 context/order strata](SSM-GROUP8-MODEL256K-R702-ORDERS.csv).
[All4608 target interval pairs](SSM-GROUP8-MODEL256K-R702-PROFILE-CALLS.csv).
[Prior8K result](SSM-GROUP8-MODEL8K-R701.md).
[Scope/checklist](SSM-GROUP8-MODEL256K-R702-PREPARATION.md).
'''
    (D / 'SSM-GROUP8-MODEL256K-R702.md').write_text(text)
    print(json.dumps(dict(passed=True, decision=choice, aggregate=a['aggregate'],
        contexts=128, hashes=v['artifact_hashes_verified'])), flush=True)

if __name__ == '__main__':
    main()
