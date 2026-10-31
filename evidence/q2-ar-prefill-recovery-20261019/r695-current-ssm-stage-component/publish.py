# SPDX-License-Identifier: MIT
"""Publish the completed current-parent observation, without new GPU work."""
import csv
import hashlib
import json
import statistics
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
A = E / 'r694-current-ssm-stage-preparation'
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2) + '\n')


p = read(H / 'window-plan.json')
root = H / p['label']
v = read(H / 'verification.json')
s = read(root / 'strong-closure.json')
release = read(root / 'release.json')
review = read(root / 'independent-review.json')
q = review['case_results']['numerical']
replay = read(H / 'remote-full-array-replay.json')
ext = read(H / 'external-check.json')
audit = read(A / 'ISA-audit.json')
assert v['passed'] and review['passed'] and replay['passed'] and ext['passed']
assert review['observation_qualified'] and q['stage_intervals_qualified']
assert not review['operator_performance_assessed'] and not q['optimization_speedup_claim']
assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == s['plan_sha256']
assert sha(root / 'strong-closure.json') == release['strong_closure_sha256'] == v['strong_sha256']
assert sha(root / 'release.json') == ext['release_sha256'] == v['release_sha256']
assert s['independent_review_exit_code'] == read(H / 'remote-full-array-replay-exit.json')['actual_exit_code'] == 0
assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
assert len(s['artifact_hashes']) == v['artifact_hashes_verified'] == 38
assert v['local_artifact_hashes_verified'] == 37 and v['full_array_CPU_replay']
assert replay['artifact_hashes_verified'] == s['artifact_hashes']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert len(ext['scans']) == 2
assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in ext['scans'])
for name, digest in s['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(root / name) == digest, name
for name, digest in p['source_sha256'].items():
    assert sha(R / name) == digest, name

pairs = q['timing']['pairs']
measured = [x for x in pairs if not x['warmup']]
assert len(pairs) == 8 and len(measured) == 6
native = sum(Fraction(str(x['native_ms'])) for x in measured) / 18
marked = sum(Fraction(str(x['candidate_ms'])) for x in measured) / 18
perturbation = float(100 * (marked / native - 1))
assert q['instrumentation_perturbation']['qualified']
assert abs(perturbation) <= 5
assert all(abs(x) <= 10 for x in q['instrumentation_perturbation']['individual_delta_pct'])
assert q['timer_calibration']['qualified']
cal_error = 100 * max(x['relative_error'] for x in q['timer_calibration']['comparisons'])
assert cal_error <= 10
rows = [x for x in q['stage_records'] if x['kind'] == 1 and x['index'] >= 2]
assert len(rows) == 6 and len(q['stage_records']) == 19
keys = ['first_lookahead_issue_ms', 'remaining_loop_to_barrier_ms', 'convolution_transpose_store_issue_ms']
intervals = {}
for key in keys:
    values = [row[key]['median'] * 1000 for row in rows]
    intervals[key] = dict(unit='microseconds', median_of_round_medians=statistics.median(values),
                          minimum_round_median=min(values), maximum_round_median=max(values),
                          additive_operator_latency=False)
with (H / 'samples.csv').open('w', newline='') as stream:
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['round', 'warmup', 'first_arm', 'calls', 'native_ms_per_call', 'marked_ms_per_call', 'perturbation_percent'])
    for x in pairs:
        writer.writerow([x['timing_round'], x['warmup'], x['first'], x['calls'],
                         x['native_ms'] / x['calls'], x['candidate_ms'] / x['calls'],
                         100 * (x['candidate_ms'] / x['native_ms'] - 1)])
with (H / 'intervals.csv').open('w', newline='') as stream:
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['kind', 'index', 'rows', 'waves', 'first_issue_median_us', 'first_issue_p95_us',
                     'remaining_loop_median_us', 'remaining_loop_p95_us', 'epilogue_issue_median_us',
                     'epilogue_issue_p95_us', 'all_wave_marker_span_ms'])
    for row in q['stage_records']:
        values = [row[key][stat] * 1000 for key in keys for stat in ['median', 'p95']]
        writer.writerow([row['kind'], row['index'], row['rows'], row['waves'], *values, row['all_wave_marker_span_ms']])
for source, name in [('samples.csv', 'SSM-CURRENT-STAGES-R695-SAMPLES.csv'),
                     ('intervals.csv', 'SSM-CURRENT-STAGES-R695-INTERVALS.csv')]:
    (D / name).write_bytes((H / source).read_bytes())
peaks = {}
for file in root.glob('*.observations.json'):
    for row in read(file):
        for key, value in row['sensors'].items():
            if key.startswith(('k10temp/temp', 'amdgpu/temp')) and key.endswith('_input'):
                sensor = key.split('/')[0]
                peaks[sensor] = max(peaks.get(sensor, 0), value / 1000)
assert peaks['k10temp'] <= 100
assert audit['passed'] and audit['exact_native_functions'] == 28
assert audit['resources']['candidate']['metadata']['.private_segment_fixed_size'] == 0
assert audit['resources']['candidate']['metadata']['.vgpr_count'] == 212
next_action = ('Use the qualified current R695 loop observation to audit Q8 reconstruction, operand delivery and WMMA reuse '
               'within the selected SSM loop before one distinct candidate. The four outer marks do not split those costs; '
               'the eight-mark spilling instrument was not run. Keep R693 lookahead OFF, normal R654 selected and MTP paused; '
               'no unchanged retry or model speed claim from diagnostic clocks.')
result = dict(schema='synapse-lie.ssm-current-stages-delivery.v1', passed=True,
    run_id=p['label'], plan_sha256=sha(H / 'window-plan.json'),
    actual_GPU_test=True, actual_GPU_numerical_qualified=True, observation_qualified=True,
    operator_performance_assessed=False, observation_perturbation_assessed=True,
    optimization_speedup_claim=False, model_inference=False, model_performance_assessed=False,
    quality_assessed=False, normal_default_changed=False, selected='R654', MTP_paused=True,
    full_array_pairs=22, FP64_witness_pairs=44, changed_graph_replays=3,
    timed_complete_array_comparisons=48, coefficient_values=122880, stage_records=19,
    calibration_max_relative_error_percent=cal_error,
    native_complete_operator_ms=float(native), marked_complete_operator_ms=float(marked),
    instrumentation_perturbation_percent=perturbation, measured_per_wave_intervals=intervals,
    pure_WMMA_or_reconstruction_latency=False, store_completion_assessed=False,
    physical_DRAM_or_occupancy_cause_assessed=False,
    CPU_preparation_CTests=9, CPU_qualifier_CTests=20, composition_tests=3,
    method_controls=60, fresh_state_controls=20, exact_native_functions=28,
    loaded_module_function_count=31, native_metadata_exact=True, used_VGPR=[211, 212],
    reserved_VGPR=[248, 248], static_LDS_bytes=[49152, 49152], scratch_bytes=[0, 0],
    eight_marker_instrument_refused_before_GPU=True, initial_failures_preserved=True,
    numerical_object_recompiled_at_qualifier=False,
    loaded_image=read(H / 'build-result.json')['image'],
    artifact_hashes_verified=38, local_artifact_hashes_verified=37,
    full_array_CPU_replay=True, raw_arrays_retained_remote=True, raw_arrays_collected_locally=False,
    strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'], released_at=release['released_at'],
    external_scans=2, external_passed=True, external_scans_precede_CPU_replay=True,
    CPU_peak_C=peaks['k10temp'], GPU_peak_C=peaks['amdgpu'], CPU_limit_C=100,
    lease_policy=p['lease_policy'], leases=p['leases'], ports=p['ports'],
    owned_GPU_work_remaining=False, future_grant=False, next=next_action)
write(H / 'result.json', result)
receipt_path = R / 'docs/development/validation/qwen-ssm-current-stages-r695-2026-10-31.json'
write(receipt_path, result)
write(R / 'third_party/gufo/qwen-ssm-current-stages.json', dict(
    license='MIT', upstream_commit='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    canonical_source='kernels/hip/qwen_flash/f16_projection_body.inc',
    canonical_source_sha256=sha(R / 'kernels/hip/qwen_flash/f16_projection_body.inc'),
    adaptation='Reversible current grid4/LDS-colour body with four outer issued-work markers. No arithmetic or precision change.',
    diagnostic_source_sha256={name: value for name, value in p['source_sha256'].items() if 'current-stages' in name},
    GPU_qualification='R695 synthetic complete operator, numerical parity and observation perturbation only',
    original_model_performance=False, normal_default=False))
interval_table = '\n'.join('| ' + name + ' | ' + f"{intervals[key]['median_of_round_medians']:.6f} | "
    + f"{intervals[key]['minimum_round_median']:.6f}–{intervals[key]['maximum_round_median']:.6f} |"
    for name, key in zip(['First lookahead issue', 'Remaining K loop through final barrier', 'Convolution/transpose/store issue'], keys))
(D / 'SSM-CURRENT-STAGES-R695.md').write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R694–R695: current selected SSM stage measurement

Actual GPU execution, independent numerical review, complete saved-array CPU
replay and external retirement pass. This diagnostic observes the current R654
grid4/LDS-colour SSM body. It is not an optimization or a model throughput test.

| Complete synthetic operator | Native | Four-marker diagnostic |
|---|---:|---:|
| GPU ms/call | {float(native):.9f} | {float(marked):.9f} |
| Observation perturbation | reference | {perturbation:+.6f}% |

The frozen absolute mean 5% and individual-pair 10% perturbation bounds pass.
The maximum clock-calibration slope error is {cal_error:.6f}% (bound 10%).
All eight pairs, including two warmups, remain in the [timing CSV](SSM-CURRENT-STAGES-R695-SAMPLES.csv).

| Per-wave interval | Median of six round medians, us | Range of round medians, us |
|---|---:|---:|
{interval_table}

The selected loop occupies the longer observed interval. It includes Q8
reconstruction, operand delivery, matrix instructions and waits; these are not
isolated costs. Waves overlap, so intervals cannot be summed into operator
latency or additive percentages. The last marker records store issue, not
global-store completion. [All 19 records and p95 values](SSM-CURRENT-STAGES-R695-INTERVALS.csv)
include tails and all timing rounds. Each timing record is the final call of a
three-call graph; GPU events include all three complete operators. R619's
pre-grid4 observation remains historical and is not substituted for this result.

## Actual tests and rejected preparation

- 22 complete array pairs are bit-exact; 44 independent FP64 witnesses pass.
- Three changed-input/coefficient graph replays, 122880 coefficient values,
  48 timed full-output comparisons, guards and 22 invalid bindings pass.
- The actual 31-function loaded image and graph functions/arguments/edges pass.
  All 28 native functions and complete metadata remain exact.
- Nine source/sanitizer CTests, three composition checks, 20 qualifier CTests,
  60 method controls and 20 fresh-state controls pass.
- 38/38 artifact hashes and the exact saved full-array CPU replay pass.
  37 metadata artifacts are local; the full raw arrays remain retained remotely.

The initial eight-marker diagnostic spills: its fixed-grid function uses 1052
scratch bytes with 382 VGPR spills. A separate compiler-anchor experiment also
spills. Both are refused before GPU execution; their source, audits and actual
failures remain. The executed four-marker body keeps the original marker
compiler anchors, zero scratch/spills, 48 KiB LDS and 64 static WMMA instructions;
used VGPR is 211 to 212, reserved VGPR stays 248. No inner-loop markers survive.
No hardware occupancy or stall cause follows from these static counts.

Initial local clock-symbol, synthetic reader-identity and qualifier compile-flag
failures are preserved with their actual exits. Their corrections precede the
frozen successful scope. No numerical guard or perturbation bound was relaxed.
The original numerical object is imported unchanged by the final qualifier.

## What remains untested

There is no new original-model PP/TG or task-quality result here. The latest
uninstrumented candidate model test is [R685](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
The latest speed candidate is [R693](SSM-B-LOOKAHEAD-COMPONENT-R693.md): +4.342859%
complete-operator latency, private OFF. Normal R654 and canonical model rates
remain unchanged. Inner-loop reconstruction versus WMMA cost is still unresolved;
an eight-marker failed build does not close it.

{next_action}

## Closure

Plan `{result['plan_sha256']}`.
Strong `{result['strong_sha256']}`.
Release `{result['release_sha256']}` at `{release['released_at']}`.

Fixture, reviewer, driver, collector and saved CPU replay exit 0. Two external
scans find owned PID/start/groups absent, KFD empty, unchanged boot/model stat and
exact registry receipt links. Scans precede CPU replay; no later scan is claimed.
Sampled CPU/GPU peaks: {peaks['k10temp']:.3f}/{peaks['amdgpu']:.3f} C, CPU bound 100 C.
Owner-waived leases/ports are empty; no lock/port action is claimed. No owned job,
waiter, reservation or future grant remains. No remote build, model hash,
conversion, install, tuning or cleanup occurred.
''')
state = read(E / 'CURRENT.json')
last = dict(label=p['label'], plan_sha256=result['plan_sha256'], strong_sha256=result['strong_sha256'],
            release_sha256=result['release_sha256'], released_at=release['released_at'],
            passed=True, actual_exit_code=0, external_passed=True, future_grant=False)
state['previous_latest_release_before_R695'] = state['latest_release']
for key in ['latest_release', 'latest_actual_release', 'latest_window', 'latest_remote_window']:
    state[key] = dict(last)
state['latest_stage_observation'] = dict(label='R695', passed=True, observation_qualified=True,
    report=str((D / 'SSM-CURRENT-STAGES-R695.md').relative_to(R)), model_PP_TG_measured=False)
state['latest_completed_block'] = 'R694/R695 current SSM four-marker GPU observation qualified; eight-marker spilling preparation retained unrun'
state['last_completed_block'] = state['latest_completed_block']
state['latest_local_preparation'] = dict(label='R694', passed=True, GPU_used=False,
    source_CTests=9, qualifier_CTests=20, exact_native_functions=28)
for key in ['runtime', 'active_runtime', 'active_gpu_window']:
    state[key] = None
for key in ['next', 'next_action', 'current_work', 'next_CPU_action']:
    state[key] = next_action
state['owned_gpu_work_remaining'] = False
state['latest_test_visibility'] = str((D / 'LATEST-EXPERIMENT-TESTS.md').relative_to(R))
write(E / 'CURRENT.json', state)
print(json.dumps(dict(passed=True, actual_GPU=True, observation_qualified=True,
    optimization_claim=False, intervals=intervals, report='SSM-CURRENT-STAGES-R695.md')))
