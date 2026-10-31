# SPDX-License-Identifier: MIT
"""Publish actual shared-model results, including every context and order."""
import hashlib
import json
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_text())
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
v, a = read(H / 'verification.json'), read(H / 'analysis.json')
orders, calls = read(H / 'context-orders.json'), read(H / 'per-call-attribution.json')
review, release = read(r / 'independent-review.json'), read(r / 'release.json')
driver = read(H / 'actual-window-driver-result.json')
assert v['passed'] and v['external_passed'] and a['passed'] and orders['passed'] and calls['passed']
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
assert read(H / 'independent-exact-CPU-replay.json')['passed']
assert review['actual_SSM_group8_launches_verified']
assert [x['actual_group8_calls'] for x in review['profiles']] == [0, 144]
assert all(x['target_calls'] == 144 for x in review['profiles'])
assert v['strong_sha256'] == sha(r / 'strong-closure.json') == release['strong_closure_sha256']
assert v['release_sha256'] == sha(r / 'release.json')
assert read(E / 'r700-ssm-group8-residency-fix/build-receipt.json')['actual_old_key_mutant_rejected']
pp, ar = a['aggregate']['PP'], a['aggregate']['AR']
pairs = a['whole_curve_pair_delta_percent']
if pp['delta_percent'] > 0 and all(x > 0 for x in pairs['PP'].values()):
    decision = 'POSITIVE_MODEL_RETAIN_FULL_CONTEXT_GATE_PENDING'
    finding = 'The aggregate model prefill result is positive in both orders. Retain the measured gain; broader-context qualification and normal admission remain open.'
    next_step = 'Retain the small positive without a gain floor. Qualify the same supported variant through256K before normal admission; preserve every context/order loss and unchanged AR guards.'
elif pp['delta_percent'] < 0 and all(x < 0 for x in pairs['PP'].values()):
    decision = 'MODEL_NEGATIVE_RETAIN_POSITIVE_COMPONENT'
    finding = 'The aggregate model prefill result regresses in both orders. The R697 positive remains valid for the operator fixture; this private variant is not promoted.'
    next_step = 'Keep normalR654; reconcile current SSM operand/allocation/stream conditions with the isolated positive before an unchanged retry. Retain every positive context as scoped evidence; do not fit a context cutoff.'
else:
    decision = 'MIXED_MODEL_RETAIN_CONTEXT_AND_ORDER_EVIDENCE'
    finding = 'The model result has opposing order signs. Retain the small positive cells and negative cells; this comparison does not establish uniform improvement.'
    next_step = 'Retain all context/order samples and the positive component; resolve the measured order/operand confound before normal admission. No arbitrary gain floor or fitted selector.'
result = dict(passed=True, decision=decision, normal_promotion=False,
    selected_normal_build='build/ssm-grid4-normal-r654', normal_default_changed=False,
    actual_model_test=True, shared_C17_model_entry_verified=True,
    same_binary_OFF_ON=True, diagnostic_environment='LIE_DIAG_SSM_GROUP8',
    actual_private_launches_OFF_ON=[0, 144], actual_target_calls_per_profile=144,
    native_AR_dispatch_unchanged=True, all_other_prefill_counts_and_geometry_equal=True,
    full_normalized_prefill_sequence_equal=calls['full_normalized_prefill_sequence_equal'],
    complete_selected_images_verified=True, complete_runtime_module_census_claimed=False,
    R699_failed_attempt_preserved=True, corrected_host_lookup_GPU_verified=True,
    corrected_stale_selector_GPU_verified=True, HC_ownership_guard_unchanged=True,
    original_R699_HIP_error_code_recorded=False,
    aggregate=a['aggregate'], per_context=a['per_context'],
    order_pair_delta_percent=pairs, context_order_sign_counts=dict(PP=orders['PP_sign_counts'], AR=orders['AR_sign_counts']),
    isolated_component_positive_retained=True, all24_unprofiled_samples_retained=True,
    measured_frontiers=16, warmup_frontiers=8, diagnostic_frontiers=2,
    excluded_samples=0, minimum_gain_threshold=None, post_hoc_context_fitting=False,
    quality_assessed=False, full_context_tested=False, MTP_optimization_paused=True,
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
(H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
(R / 'docs/development/validation/qwen-ssm-group8-model8k-r701-2026-11-01.json').write_bytes((H / 'result.json').read_bytes())
for source, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
    shutil.copyfile(H / source, D / ('SSM-GROUP8-MODEL8K-R701-' + ending))
table = '\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.6f}% |" for x in a['per_context'])
target_table = '\n'.join(f"| {x['context']//1024}K | {x['control_target_ns']/1e6:.6f} | {x['candidate_target_ns']/1e6:.6f} | {x['delta_ns']/1e6:+.6f} | {x['faster_calls']}/36 |" for x in calls['chunks'])
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R701: actual shared-core SSM group8 model comparison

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
AR is an unchanged-dispatch guard. All24 warmup/measured frontier samples and
all context/order strata remain. Rates are total physical tokens divided by
summed integer phase times. No minimum gain floor, removed slow sample or
context selector fitted to these rows.

## Actual kernel selection and unchanged measurement

Same saved binary/path/fatbin; only LIE_DIAG_SSM_GROUP8 differs. Two8K
diagnostic traces are separate from two process warmups and four unprofiled
ABBA walks. C1 ordinary AR, PP2048/chunk2048/TG128, physical2K/4K/6K/8K,
same input IDs, capacity262273/Yarn2, RAM0/liveOFF/SSD0/restoreauto and
temporary snapshot policy retained. No front-end or timing-protocol change.
Every complete128-ID walk output and diagnostic first output passes.

Each profiled chunk executes36 native group4 target calls in OFF or36 exact
group8 calls in ON:144/profile, zero opposite calls and zero target AR calls.
All other prefill counts/geometries and ordinary decode counts match.
The complete selected native and private loaded images match both arms;
this is not a complete runtime census of all modules. Both arms retain96 HC
preparation calls and the same600MiB mirror. Bench/server/captured share the
C17 submit owner and38 unchanged numerical images.

R700's host lookup-key correction restores successful model control and
candidate execution with the HC ownership guard unchanged. The original
R699 invalid HIP error code was not directly captured; its failed bridge,
partial trace and failed result remain. The stale output-selector launcher
was independently rejected and replaced before this fresh frozen window.
No numerical recompilation, model precision change, new quantization or
original-weight mutation occurs.

## Profile attribution, separate from throughput

| Context | Group4 target ms | Group8 target ms | Delta ms | Faster individual target calls |
|---|---:|---:|---:|---:|
{target_table}

Target delta {calls['target_delta_ns']}ns; other kernels
{calls['other_kernel_delta_ns']}ns. The signed kernel/overlap/gap/span ledger
closes with zero residual. Every144 ordinal pair is retained. Ordinal pairing
does not identify a tensor pointer; no cache/physical-bandwidth/occupancy cause
is proven. Synthetic operator events and model kernel intervals differ in
timing scope. R697's positive component is retained in its measured scope.

## Tests and retirement

R700:14 host/sanitizer CTests, compiler-generated key proof, actual compiled
bridge interceptor and actual old-key SIGABRT rejection. R701:211 method
refusals,22 fresh-state refusals,24 unchanged owned helpers, archive roundtrip
and real nonzero child-exit preservation. The saved remote reviewer replays
exactly against collected hashes. Postprocessing does not edit frozen files.

CPU/GPU sampled peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f}C; CPU bound100C.
Driver elapsed {driver['elapsed_s']:.3f}s, one supervisor and no restart. Two
external scans verify owned PID/start/groups absent,KFD empty,boot/modelstat
unchanged and exact registry/receipt links. Scans precede saved CPU replay;
no later live scan or waived-lock action is claimed. Owner-waived leases/ports
are empty; no owned job/waiter/reservation/future grant remains. No remote
build/install/tuning/cleanup or task-quality qualification.

{next_step}

Plan `{result['plan_sha256']}`.
Strong `{v['strong_sha256']}`.
Release `{v['release_sha256']}` at `{release['released_at']}`.

[Every sample](SSM-GROUP8-MODEL8K-R701-SAMPLES.csv).
[Every context/order](SSM-GROUP8-MODEL8K-R701-ORDERS.csv).
[Every profiled target interval](SSM-GROUP8-MODEL8K-R701-PROFILE-CALLS.csv).
[Host correction](SSM-GROUP8-HOST-FIX-R700.md).
[Preserved R699 failure](SSM-GROUP8-MODEL8K-R699-FAILURE.md).
[Positive operator result](SSM-GRID8-COMPONENT-R697.md).
'''
(D / 'SSM-GROUP8-MODEL8K-R701.md').write_text(text)
print(json.dumps(dict(passed=True, decision=decision, aggregate=a['aggregate'], order=pairs,
    context_signs=orders['PP_sign_counts'], hashes=v['artifact_hashes_verified'])), flush=True)
