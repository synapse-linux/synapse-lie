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
V = ROOT / 'docs/development/validation/qwen-hc-down-rowpair-component-r707-2026-11-01.json'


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
assert case['full_output_pairs'] == 162 and case['full_rows_FP64_checked'] == 10880
assert case['encoded_operand_cases'] == 34 and case['timed_complete_arrays'] == 256
assert case['graph_contract'] == dict(graphs=3, nodes=34, edges=31,
    explicit_arguments=102, native_arguments=3, candidate_arguments=3)
assert case['actual_GPU_launch_proven'] and not case['model_inference']
transcript = [json.loads(line) for line in (run / 'numerical/fixture.stdout.jsonl').read_text().splitlines()]
pairs = [row for row in transcript if 'timing_round' in row]
assert pairs == case['timing']['all_pairs'] and len(pairs) == 8
assert [row['timing_round'] for row in pairs] == list(range(8))
assert all(row['warmup'] == (i < 2) and row['first'] == i % 2
           and row['calls'] == 192 and row['conditioning_replays'] == 128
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
assert sum(row['candidate_ms'] < row['native_ms'] for row in measured) == 0
assert all(row['latency_delta_percent'] > 0 for row in orders)
observations = read(run / 'case-0-numerical.observations.json')
cpu_peak = max(row['sensors']['k10temp/temp1_input'] / 1000 for row in observations)
gpu_peak = max(row['sensors']['amdgpu/temp1_input'] / 1000 for row in observations)
assert cpu_peak <= 100
receipt = dict(label=plan['label'], plan_sha256=sha(H / 'window-plan.json'),
    strong_sha256=sha(run / 'strong-closure.json'), release_sha256=sha(run / 'release.json'),
    released_at=release['released_at'], passed=True, future_grant=False,
    leases=[], ports=[], lease_policy='owner-waived-five-fds', external_scans=2)
result = dict(label='R707', passed=True,
    decision='NUMERICALLY_QUALIFIED_OPERATOR_REGRESSION',
    actual_GPU_launch_proven=True, full_output_pairs=162, full_rows_FP64_checked=10880,
    encoded_operand_cases=34, timed_complete_arrays=256,
    graph_contract=case['graph_contract'], one_bit_defects_rejected=34,
    invalid_GPU_bindings_refused=22, timing=dict(**timing, order_strata=orders,
        measured_pairs=6, warmup_pairs=2, faster_pairs=0, all_pairs=pairs),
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
    next='Re-audit current dominant ordinary-AR Q8 delivery/layout and its historical evidence for a distinct lossless reduction. Keep HC rowpair and fixed6144 OFF, normal R654 and MTP pause; no unchanged retry or unmeasured hardware ceiling.')
write(H / 'result.json', result)
with (H / 'samples.csv').open('w', newline='') as output:
    fields = ['timing_round', 'warmup', 'first', 'calls', 'conditioning_replays', 'native_ms', 'candidate_ms']
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
(D / 'HC-DOWN-ROWPAIR-COMPONENT-R707-SAMPLES.csv').write_bytes((H / 'samples.csv').read_bytes())
write(V, result)
rows = '\n'.join('| {timing_round} | {warmup} | {first} | {native_ms:.8f} | {candidate_ms:.8f} |'.format(**row)
                 for row in pairs)
report = f'''<!-- SPDX-License-Identifier: MIT -->
# R707: actual ordinary-AR HC-down row-pair GPU comparison

The exact R706 numerical object runs on `.157`/gfx1151. Correctness, actual
loaded code/graphs, review, replay and retirement pass. The private two-output-
row instance regresses in every measured pair and both order means. Keep it
OFF; normal R654 remains selected. No original-model PP/TG or task quality
is claimed from this synthetic complete-operator result.

| Complete HC-down operator | Native | Two output rows/block |
|---|---:|---:|
| Mean per call | {timing['native_ms_per_call'] * 1000:.9f} us | {timing['candidate_ms_per_call'] * 1000:.9f} us |
| Latency change | - | {timing['latency_delta_percent']:+.9f}% |
| Native-first latency change | - | {orders[0]['latency_delta_percent']:+.9f}% |
| Candidate-first latency change | - | {orders[1]['latency_delta_percent']:+.9f}% |
| Faster measured pairs | - | 0/6 |

No arbitrary gain threshold is applied. All slow samples and both warmups
are retained. This concrete result supplies no reason to retry the unchanged
instance in a model benchmark; it does not veto the HC family or another
regime/layout. Lower source input traffic is not a measured acceleration.

## Actual boundary and numerical evidence

Both arms consume original F16 weights M320/K10240 and one F32 input row,
then publish all320 F32 outputs. The native grid is320, the candidate160;
both use512 threads and preserve the per-output ordered FMA and wave32 /
16-wave reduction. No normalization, SiLU, weight packing, activation narrowing
or model representation changes are hidden in one arm. The exact R706 object
is imported without numerical recompilation; all32 original functions/metadata
remain exact. Actual full loaded33-function module SHA256:
`{case['loaded_codeobjects']['candidate']['expected_sha256']}`.

- Fifteen direct cases cover three allocation origins and five asymmetric,
  large-finite, sparse, half-subnormal and zero patterns. Three changed-input
  graph replays and16 distinct timing-bank references complete34 operand cases.
- All162 full output pairs pass bit comparison, guards and input immutability.
  An independent CPU reader checks all320 rows/case against FP64:10880 rows.
  It rejects34 one-bit mutants from the actual saved arrays. All256 complete
  timed output arrays pass against their retained references.
- The three actual graphs have34 nodes,31 edges and102 explicit pointer
  arguments. Native/candidate symbols, distinct loans, grids,512-thread blocks
  and dependencies all verify. Twenty-two invalid GPU bindings refuse without
  output mutation. Preparation's42 CPU refusals/mode and24 machine-order controls
  retain their separate CPU/static scope.
- Fixture, frozen reviewer, original driver, collector and exact saved-array
  CPU replay exit0. All29 artifact hashes verify,28 locally collected. The raw
 225024136-byte uncompressed archive stays remotely retained and hash-bound;
  its compressed size is {replay['raw_arrays_bytes']['numerical']} bytes, outside Git.

## Every timing sample

Each event spans12 graph replays of16 distinct matrices:192 complete matvecs.
Each arm first executes128 conditioning graph replays, equally excluded from
the event. Timing weights total104857600 bytes. These source bytes are not a
physical cache-residency or DRAM-counter measurement. The first two rounds are
predeclared warmups; first=0 is native-first and first=1 candidate-first.
The table gives total event milliseconds per192 calls, not per-call latency.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
{rows}

[All raw event samples](HC-DOWN-ROWPAIR-COMPONENT-R707-SAMPLES.csv).

Sampled fixture CPU/GPU peaks are {cpu_peak:.3f}/{gpu_peak:.3f} C, under the
100 C CPU bound. Sensors cover the whole command, including preparation and
compression, and are not event-aligned. No occupancy, register, cache, clock
or physical-bandwidth cause is established. The resource/source tradeoff is
recorded in R706; this timing result qualifies only its concrete operator scope.

## Actual tests, failure and closure

The independent reader passes32 CPU negative controls, including strict warmup
types, graph arguments/grids/dependencies/loans, missing archives, guards,
nonfinite inputs and wrong full-row FP64 output. The unchanged owned-lifecycle
helpers pass60 method/failure/stage controls and20 fresh-state controls. The
first local qualifier link exited1 at the missing existing C17 inject-parts
policy dependency. Adding the existing token-ops source resolves it; original
argv/log/exit1 remain. No numerical object rebuild or GPU work came from that
failed local link.

Plan `{receipt['plan_sha256']}`; strong
`{receipt['strong_sha256']}`; release
`{receipt['release_sha256']}` at `{receipt['released_at']}`.
Two saved external scans verify owned PID/start/groups absent, KFD empty,
unchanged boot/model metadata and exact registry/receipt links. Owner-waived
leases=[] and ports=[]: no five-lock or port-scan action is claimed. Scans
precede CPU replay; no later live scan is asserted. No owned job, waiter,
reservation or future grant remains from this scope. No remote build/install/
tuning/model hash/conversion/cleanup or foreign process termination occurs.

The next distinct intake re-audits dominant ordinary-AR Q8 lossless delivery /
layout against current callers and historical evidence. HC rowpair and fixed6144
stay OFF. The PP2300/ordinary-AR37 objectives remain open, normal R654 remains
selected and MTP optimization stays paused. R702 remains the latest model test.

[R706 implementation and preparation tests](HC-DOWN-ROWPAIR-PREPARATION-R706.md).
[Latest complete PP2048/chunk2048/TG128 model test](SSM-GROUP8-MODEL256K-R702.md).
[Typed result](../../../../../development/validation/qwen-hc-down-rowpair-component-r707-2026-11-01.json).
'''
report_path = D / 'HC-DOWN-ROWPAIR-COMPONENT-R707.md'
report_path.write_text(report)
write(H / 'publication-verification.json', dict(passed=True, GPU_used=False,
    independent_Fraction_recalculation=True, all_eight_pairs_preserved=True,
    result_sha256=sha(H / 'result.json'), report_sha256=sha(report_path),
    validation_sha256=sha(V), samples_sha256=sha(H / 'samples.csv'),
    local_artifact_hashes_rechecked=local_count, remote_replay_artifacts=29,
    exact_review_replay=True, receipt=receipt))
print(json.dumps(dict(passed=True, timing=timing, orders=orders,
    CPU_peak_C=cpu_peak, GPU_peak_C=gpu_peak, decision=result['decision'])))
