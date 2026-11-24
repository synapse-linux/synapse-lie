# SPDX-License-Identifier: MIT
"""Publish every model rate and order, retaining isolated/model counterevidence."""
import hashlib
import json
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
a = read(H / 'analysis.json')
v = read(H / 'verification.json')
orders = read(H / 'context-orders.json')
calls = read(H / 'per-call-attribution.json')
review = read(r / 'independent-review.json')
release = read(r / 'release.json')
driver = read(H / 'actual-window-driver-result.json')
assert a['passed'] and v['passed'] and v['external_passed'] and orders['passed'] and calls['passed']
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
assert read(H / 'independent-exact-CPU-replay.json')['passed']
assert review['actual_output_complete_tile_launches_verified']
assert [x['actual_complete_tile_calls'] for x in review['profiles']] == [0, 144]
assert all(x['target_calls'] == 144 for x in review['profiles'])
assert v['artifact_hashes_verified'] == 147
assert v['strong_sha256'] == sha(r / 'strong-closure.json') == release['strong_closure_sha256']
assert v['release_sha256'] == sha(r / 'release.json')
pp, ar = a['aggregate']['PP'], a['aggregate']['AR']
pairs = a['whole_curve_pair_delta_percent']
assert pp['delta_percent'] < 0 and all(x < 0 for x in pairs['PP'].values())
assert orders['PP_sign_counts']['both_negative'] == 4
result = dict(passed=True, decision='RETAIN_NORMAL_MODEL_PP_REGRESSION',
    normal_promotion=False, retain_for_unchanged_full_context_retry=False,
    isolated_component_positive_retained=True, model_counterevidence_retained=True,
    selected_normal_build='build/ssm-grid4-normal-r654', selected_normal_changed=False,
    actual_model_test=True, same_binary_OFF_ON=True, actual_target_launches_per_profile=144,
    actual_private_launches_OFF_ON=[0, 144], native_AR_dispatch_unchanged=True,
    all_other_prefill_counts_and_geometry_equal=True, all_normalized_prefill_sequences_equal=calls['full_normalized_prefill_sequence_equal'],
    loaded_selected_complete_images_verified=True, complete_runtime_module_census_claimed=False,
    shared_C17_model_entry_verified=True, shared_bench_server_captured_fatbin=True,
    aggregate=a['aggregate'], per_context=a['per_context'], order_pair_delta_percent=pairs,
    context_order_sign_counts=dict(PP=orders['PP_sign_counts'], AR=orders['AR_sign_counts']),
    measured_frontiers=16, warmup_frontiers=8, diagnostic_frontiers=2,
    all24_unprofiled_samples_preserved=True, excluded_samples=0,
    minimum_gain_threshold=None, post_hoc_context_fitting=False,
    quality_assessed=False, full_context_tested=False, MTP_optimization_paused=True,
    signed_profile_target_delta_ns=calls['target_delta_ns'], signed_other_kernel_delta_ns=calls['other_kernel_delta_ns'],
    signed_profile_interval_deltas_ns=calls['signed_interval_deltas_ns'], signed_profile_closure_residual_ns=0,
    regression_not_confined_to_first_dispatch=calls['regression_not_confined_to_first_dispatch'],
    ordinal_pairing_is_not_observed_tensor_identity=True, hardware_cache_or_bandwidth_cause_proven=False,
    synthetic_event_and_model_kernel_intervals_have_different_timing_scope=True,
    artifact_hashes_verified=147, exact_CPU_replay=True, external_retirement_passed=True,
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
    released_at=release['released_at'], CPU_peak_C=a['CPU_peak_C'], GPU_peak_C=a['GPU_peak_C'],
    driver_elapsed_s=driver['elapsed_s'], waived_leases=[], waived_ports=[],
    owned_GPU_work_remaining=False, future_grant=False, goal_complete=False,
    next='Keep normal R654. Reconcile actual producer/operand/stream conditions with the isolated fixture before another trial of this exact leaf; no cold-start-only explanation, fitted context cutoff or unchanged full-context retry. The larger current Q8/SSM/Q2 families remain open.')
(H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
validation = R / 'docs/development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json'
validation.write_bytes((H / 'result.json').read_bytes())
for source, name in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
    shutil.copyfile(H / source, D / ('OUTPUT-COMPLETE-TILE-MODEL8K-R685-' + name))
table = '\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.6f}% |" for x in a['per_context'])
target_table = '\n'.join(f"| {x['context']//1024}K | {x['control_target_ns']/1e6:.6f} | {x['candidate_target_ns']/1e6:.6f} | {x['delta_ns']/1e6:+.6f} | {x['first_dispatch_delta_ns']/1e6:+.6f} | {x['remaining35_delta_ns']/1e6:+.6f} |" for x in calls['chunks'])
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R685: actual complete-tile Q8 output model comparison

The candidate regresses model prefill and stays OFF. The isolated R683 operator
positive remains valid in its own scope; it did not establish a model gain.
All eight original-model commands, preflights, independent review and original
driver exit 0. All 147 artifact hashes, exact saved CPU replay and two external
retirement scans pass. Normal R654 remains selected; MTP optimization is paused.

| Context | OFF PP tok/s | ON PP tok/s | PP change | OFF AR tok/s | ON AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}
| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.6f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.6f}% |

Aggregate PP AB/BA: {pairs['PP']['a']:+.6f}% / {pairs['PP']['b']:+.6f}%.
Every context has negative PP in both pairs, including the smallest 2K point.
Aggregate AR AB/BA: {pairs['AR']['a']:+.6f}% / {pairs['AR']['b']:+.6f}%.
AR is an unchanged-dispatch guard with opposing order signs, not a decode
optimization or an identified decode regression cause. All 24 warmup/measured
frontier samples and all context/order strata remain. No gain floor, discarded
slow sample or fitted context cutoff. Rates use total tokens divided by summed
integer phase times, not averages of tok/s.

## Unchanged benchmark and verified call chain

Same saved executable/path/fatbin; sole `LIE_DIAG_OUTPUT_COMPLETE_TILE=0/1`.
Two separate 8K diagnostic traces, two process warmups, then four measured ABBA
corpus walks. C1 ordinary AR, PP2048/chunk2048/TG128, physical 2K/4K/6K/8K,
same IDs, capacity262273/Yarn2, RAM0/liveOFF/SSD0/restore auto. The frontend,
cache protocol, EOS policy, native AR/tail paths and normal HC/SSM stay intact.
No model conversion, new quantization or precision narrowing.

The actual shared C17 API entry calls either the retained native host alias
or exact R682/R683 complete-tile function. Public CMake builds the imported
objects, actual C17 owner and host-only residency bridge. Bench, server and
captured client share the same GPU bytes. No executor rewrite or numerical
recompilation was needed. This is an incremental source/target build, not a
clean full-product build claim.

Each profiled chunk has 36 native target calls in OFF or 36 exact complete-tile
calls in ON: 144 per profile, zero opposite calls and zero target calls in AR.
All other prefill counts/geometries, normalized complete prefill sequences and
ordinary decode counts match. Both complete selected native/private images
match in both arms; this is not a full runtime census of every module.
Both arms retain 96 HC preparation calls and their 600 MiB mirror. All 26
physical-input/frontier records, every full 128-ID walk output and both single
diagnostic outputs pass. This is deterministic regression evidence, not
Terminal Bench or task-quality qualification.

## The model slowdown is observable, not a missing connection

The two diagnostic profiles retain the following target intervals:

| Context | Native target ms | Complete-tile target ms | Delta ms | First dispatch delta ms | Remaining35 delta ms |
|---|---:|---:|---:|---:|---:|
{target_table}

Total target delta is {calls['target_delta_ns']} ns; other kernel delta is
{calls['other_kernel_delta_ns']} ns. All-kernel delta is {calls['signed_interval_deltas_ns']['kernel_ns']} ns,
and prefill-span delta is {calls['signed_interval_deltas_ns']['span_ns']} ns. The signed kernel,
overlap and gap ledger closes exactly with zero residual. These traces are
excluded from throughput. The extra time is not confined to the first target
dispatch: the remaining 35 calls also regress in all four chunks. A cold-start-only
explanation is therefore unsupported by these observations.

All 144 target intervals and their actual dispatch IDs are published. Ordinals
are not captured model tensor pointers. Registers, LDS and zero scratch remain
the qualified values; cache traffic, physical bandwidth and a cause-specific
hardware explanation are unmeasured. Isolated graph-event averages and in-model
single-kernel intervals have different timing scopes; their absolute times are
not compared as if they were the same benchmark.

Next: reconcile the actual producer, operands and stream conditions with the
isolated fixture before another trial of this exact specialization. Do not
repeat it unchanged through 256K or infer a prefix cutoff from these samples.
Larger current Q8/SSM/Q2 stage work and the broader PP/AR goals remain open.

## Tests, failures and complete retirement

R684 passes 12 CPU/sanitizer tests of the actual C17 submit entry and host HIP
residency bridge, plus 13 public-CMake object/scope refusals and normal-OFF
inertness. The initial public target lacked the cross-directory producer rule
for its external objects; its original exit1/log is retained. Explicit producer
dependencies fix it; the actual public targets, three client links and all 37
normal images plus the exact qualified image pass. Numerical GPU code is not
rebuilt. All unrelated archive members and native host text remain exact.

R685 passes 205 method-refusal controls, 22 fresh-state/binding controls, 24
unchanged ownership helpers, full archive roundtrip and real child exit7
preservation. Postprocessing added after freeze is CPU/read-only; the frozen
commands, helpers, traces, assertions and reviewer are unchanged.

Sampled CPU/GPU peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f} C; CPU bound100 C.
Driver elapsed {driver['elapsed_s']:.3f} seconds. Same original supervisor, no restart.
Strong/release and external scans verify owned PID/start/groups absent, KFD
empty, unchanged boot/model metadata and exact registry links. External scans
precede CPU replay; no extra post-replay scan or waived-lock/port operation is
claimed. Waived leases=[]/ports=[]; no owned GPU job, lease, waiter, reservation
or future grant remains. No remote build/install/tuning/model hash/conversion/cleanup.

MIT dense-projection provenance remains at independently pinned Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; the existing licenses and numerical
body are retained. New C17 submission/CMake/residency glue is first-party MIT.

Plan `{result['plan_sha256']}`.
Strong `{v['strong_sha256']}`.
Release `{v['release_sha256']}` at `{release['released_at']}`.

[Every warmup/measured sample](OUTPUT-COMPLETE-TILE-MODEL8K-R685-SAMPLES.csv).
[Every context/order stratum](OUTPUT-COMPLETE-TILE-MODEL8K-R685-ORDERS.csv).
[Every diagnostic target dispatch](OUTPUT-COMPLETE-TILE-MODEL8K-R685-PROFILE-CALLS.csv).
[Isolated R683 result](OUTPUT-FIXED-R683.md).
[Typed model validation](../../../../../development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json).
'''
(D / 'OUTPUT-COMPLETE-TILE-MODEL8K-R685.md').write_text(text)
print(json.dumps(dict(passed=True, decision=result['decision'], aggregate=result['aggregate'], hashes=147)))
