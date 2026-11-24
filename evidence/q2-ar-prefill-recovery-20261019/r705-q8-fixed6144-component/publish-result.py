# SPDX-License-Identifier: MIT
"""Publish independently recomputed timings from the already closed GPU run."""
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
V = ROOT / 'docs/development/validation/qwen-q8-fixed6144-component-r705-2026-11-01.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


plan = read(H / 'window-plan.json')
run = H / plan['label']
strong = read(run / 'strong-closure.json')
release = read(run / 'release.json')
review = read(run / 'independent-review.json')
external = read(H / 'external-check.json')
replay = read(H / 'remote-full-array-replay.json')
verification = read(H / 'verification.json')
driver = read(H / 'actual-window-driver-result.json')
assert all(x['passed'] for x in (strong, release, review, external, replay, verification))
assert driver['actual_child_exit_code'] == 0 and not driver['timeout']
assert strong['plan_sha256'] == release['plan_sha256'] == sha(H / 'window-plan.json')
assert release['strong_closure_sha256'] == sha(run / 'strong-closure.json')
assert external['release_sha256'] == sha(run / 'release.json')
assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
assert external['registry_tail']['receipt_sha256'] == sha(run / 'release.json')
assert len(external['scans']) == 2
for scan in external['scans']:
    assert not scan['owned_pids'] and not scan['kfd']
    assert all(not group for group in scan['groups'].values())
assert read(H / 'external-check-exit.json')['actual_exit_code'] == 0
assert read(H / 'remote-full-array-replay-exit.json')['actual_exit_code'] == 0
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert replay['full_array_cpu_replay'] == review
assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
local_count = 0
for name, digest in strong['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(run / name) == digest, name
        local_count += 1
assert local_count == 28 and len(strong['artifact_hashes']) == 29

case = review['case_results']['numerical']
assert case['full_output_pairs'] == 45 and case['full_rows_FP64_checked'] == 53760
assert case['encoded_operand_cases'] == 21 and case['timed_complete_arrays'] == 48
assert case['graph_contract'] == dict(graphs=3, nodes=8, edges=5,
    explicit_arguments=44, native_arguments=8, candidate_arguments=3)
assert case['actual_GPU_launch_proven'] and not case['model_inference']
transcript = [json.loads(line) for line in (run / 'numerical/fixture.stdout.jsonl').read_text().splitlines()]
pairs = [row for row in transcript if 'timing_round' in row]
assert pairs == case['timing']['all_pairs'] and len(pairs) == 8
assert [row['timing_round'] for row in pairs] == list(range(8))
assert all(row['warmup'] == (i < 2) and row['first'] == i % 2
           and row['calls'] == 96 and row['conditioning_replays'] == 8
           for i, row in enumerate(pairs))
measured = pairs[2:]


def rate(rows):
    native = sum(Fraction(str(row['native_ms'])) / row['calls'] for row in rows) / len(rows)
    candidate = sum(Fraction(str(row['candidate_ms'])) / row['calls'] for row in rows) / len(rows)
    return dict(native_ms_per_call=float(native), candidate_ms_per_call=float(candidate),
                latency_delta_percent=float(100 * (candidate / native - 1)))


timing = rate(measured)
for key, value in timing.items():
    assert math.isclose(value, case['timing'][key], rel_tol=1e-10, abs_tol=1e-12), key
orders = [dict(first_arm=first, **rate([row for row in measured if row['first'] == first]))
          for first in (0, 1)]
for actual, saved in zip(orders, case['timing']['order_strata']):
    assert actual['first_arm'] == saved['first_arm']
    assert math.isclose(actual['latency_delta_percent'], saved['latency_delta_percent'], abs_tol=1e-10)
assert sum(row['candidate_ms'] < row['native_ms'] for row in measured) == 2
assert all(row['latency_delta_percent'] > 0 for row in orders)
observations = read(run / 'case-0-numerical.observations.json')
cpu_peak = max(row['sensors']['k10temp/temp1_input'] / 1000 for row in observations)
gpu_peak = max(row['sensors']['amdgpu/temp1_input'] / 1000 for row in observations)
assert cpu_peak <= 100
receipt = dict(label=plan['label'], plan_sha256=sha(H / 'window-plan.json'),
    strong_sha256=sha(run / 'strong-closure.json'), release_sha256=sha(run / 'release.json'),
    released_at=release['released_at'], passed=True, future_grant=False,
    leases=[], ports=[], lease_policy='owner-waived-five-fds', external_scans=2)
result = dict(label='R705', passed=True,
    decision='NUMERICALLY_QUALIFIED_OPERATOR_NO_OBSERVED_GAIN',
    actual_GPU_launch_proven=True, full_output_pairs=45, full_rows_FP64_checked=53760,
    encoded_operand_cases=21, timed_complete_arrays=48,
    graph_contract=case['graph_contract'], one_bit_defects_rejected=21,
    invalid_GPU_bindings_refused=22, timing=dict(**timing, order_strata=orders,
        measured_pairs=6, warmup_pairs=2, faster_pairs=2, all_pairs=pairs),
    artifact_hashes_verified=29, local_artifact_hashes_verified=28,
    exact_CPU_replay=True, external_retirement_passed=True,
    CPU_sampled_peak_C=cpu_peak, GPU_sampled_peak_C=gpu_peak,
    sampled_clocks_event_aligned=False,
    model_inference=False, model_performance_assessed=False, quality_assessed=False,
    private_option_enabled=False, normal_default_changed=False,
    normal_selected='R654', MTP_optimization_paused=True,
    raw_arrays_retained_remote=replay['raw_arrays_paths'],
    raw_arrays_bytes=replay['raw_arrays_bytes'], raw_arrays_collected_locally=False,
    receipt=receipt, GPU_work_remaining=False,
    next='Reprice current HC ordinary-AR shapes and reuse from closed R702 traces and actual callers before a distinct variant; no unchanged fixed6144 model retry.')
write(H / 'result.json', result)
with (H / 'samples.csv').open('w', newline='') as output:
    fields = ['timing_round', 'warmup', 'first', 'calls', 'conditioning_replays', 'native_ms', 'candidate_ms']
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
(D / 'Q8-FIXED6144-COMPONENT-R705-SAMPLES.csv').write_bytes((H / 'samples.csv').read_bytes())
write(V, result)
rows = '\n'.join('| {timing_round} | {warmup} | {first} | {native_ms:.8f} | {candidate_ms:.8f} |'.format(**row)
                 for row in pairs)
report = f'''<!-- SPDX-License-Identifier: MIT -->
# R705: actual fixed6144 GPU numerical and complete-operator test

The R704 private ordinary-AR Q8 kernel has now run on `.157`/gfx1151.
All numerical, graph, loaded-image, review, replay and retirement gates pass.
The timing mean is slightly slower in both execution orders; the private
option remains OFF and normal R654 remains selected. This is a complete
encoded-input operator measurement, not original-model PP/TG or task quality.

| Measured complete matvec | Generic control | Fixed6144 candidate |
|---|---:|---:|
| Mean latency per call | {timing['native_ms_per_call'] * 1000:.9f} us | {timing['candidate_ms_per_call'] * 1000:.9f} us |
| Candidate latency change | - | {timing['latency_delta_percent']:+.9f}% |
| Control-first latency change | - | {orders[0]['latency_delta_percent']:+.9f}% |
| Candidate-first latency change | - | {orders[1]['latency_delta_percent']:+.9f}% |
| Faster measured pairs | - | 2/6 |

No gain floor was applied. Two faster pairs and all four slower pairs are
retained. This tiny negative observation does not prove a general slowdown;
it supplies no measured benefit for this instance and no reason to repeat it
unchanged in a full-model benchmark.

## Boundary and actual numerical coverage

Both arms execute M2560/K6144/rows1,32 threads/wave32, original Q8_0 weights
and already encoded Q8_1 input through the F32 output store. Input
quantization is outside BOTH boundaries and is unchanged. The exact R704
object is imported without numerical recompilation. The actual loaded module
has97 functions and SHA256
`{case['loaded_codeobjects']['candidate']['expected_sha256']}`.
The native8-argument and candidate3-argument symbols, all44 explicit graph
arguments, geometry,8 nodes and5 dependency edges are independently verified.

- 15 direct cases cover three allocation origins and five asymmetric/extreme/
  sparse-cancellation/subnormal/zero-scale patterns; three changed-input graph
  cases and three timing-bank references complete21 encoded operand cases.
- 45 full control/candidate output pairs pass bit comparison, guard and input
  immutability checks. All2560 rows/case are checked against FP64:53760 rows.
  The checker rejects21 one-bit output mutants from actual saved arrays.
- Three changed-input replays pass. All48 complete timed output arrays are
  checked. Twenty-two invalid borrowed bindings/regimes refuse without output
  mutation; the earlier C17/source/sanitizer gates remain separately recorded.
- Reviewer/driver/collector and independent saved-array CPU replay exit0.
  All29 artifact hashes verify,28 collected locally; the299105089-byte raw
  archive remains remotely retained and hash-bound, outside Git.

## Every warmup and measured pair

Each event interval covers96 complete matvec calls, replaying a three-bank
graph32 times. Each arm has eight conditioning replays. The first two rounds
are the predeclared warmups; six measured rounds alternate first arm.
`first=0` is control-first, `first=1` candidate-first. Values below are total
event milliseconds per96 calls; only the means above are per call.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
{rows}

[Machine-readable samples](Q8-FIXED6144-COMPONENT-R705-SAMPLES.csv).

The three weight banks total50135040 bytes, not a measured physical-cache or
DRAM-traffic guarantee. Coarse sensors sampled CPU/GPU peaks
{cpu_peak:.3f}/{gpu_peak:.3f} C, below the100 C CPU bound. These samples cover
the whole fixture, including preparation/compression; their clock readings
are not event-aligned. No clock-normalized speed, occupancy, hardware-cache
cause, bandwidth ceiling or model t/s is inferred.

## Closure and remaining work

Plan `{receipt['plan_sha256']}`; strong
`{receipt['strong_sha256']}`; release
`{receipt['release_sha256']}` at `{receipt['released_at']}`.
Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]: no five-lock reacquisition or port scan is claimed. The scans
precede the saved CPU replay; no later live scan is asserted. No owned job,
waiter, reservation or future grant remains from this scope.

The first publication invocation exited2 because its script had not been
created; that CPU failure is retained separately. No GPU work was restarted.
Actual bench/server model linking and selection of this private instance have
not been qualified, and no PP/TG result is claimed for it. R702 remains the
latest completed original-model benchmark. The next distinct intake is current
HC ordinary-AR source bytes/reuse from the retained R702 trace and callers,
before choosing another concrete variant. MTP optimization remains paused.

[R704 implementation and six CPU tests](Q8-FIXED6144-PREPARATION-R704.md).
[Latest original-model PP2048/TG128 through256K](SSM-GROUP8-MODEL256K-R702.md).
[Typed result](../../../../../development/validation/qwen-q8-fixed6144-component-r705-2026-11-01.json).
'''
(D / 'Q8-FIXED6144-COMPONENT-R705.md').write_text(report)
publication = dict(passed=True, GPU_used=False, all_samples_preserved=True,
    independent_Fraction_recalculation=True, local_artifact_hashes_rechecked=local_count,
    remote_replay_artifacts=29, exact_review_replay=True,
    result_sha256=sha(H / 'result.json'), validation_sha256=sha(V),
    report_sha256=sha(D / 'Q8-FIXED6144-COMPONENT-R705.md'),
    samples_sha256=sha(H / 'samples.csv'), receipt=receipt)
write(H / 'publication-verification.json', publication)
print(json.dumps(dict(passed=True, timing=timing, orders=orders,
    CPU_peak_C=cpu_peak, GPU_peak_C=gpu_peak, result_sha256=publication['result_sha256'])))
