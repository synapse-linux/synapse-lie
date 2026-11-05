# SPDX-License-Identifier: MIT
"""Publish complete HC-up event timings after numerics, exact replay and release."""
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def durations(rows):
    assert rows
    native = sum(Fraction(str(row['native_ms'])) / row['calls'] for row in rows) / len(rows)
    candidate = sum(Fraction(str(row['candidate_ms'])) / row['calls'] for row in rows) / len(rows)
    return dict(native_ms_per_call=float(native), candidate_ms_per_call=float(candidate),
                latency_delta_percent=float(100 * (candidate / native - 1)))


p = read(H / 'window-plan.json')
root = H / p['label']
verification, replay = read(H / 'verification.json'), read(H / 'independent-exact-CPU-replay.json')
strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
review, external = read(root / 'independent-review.json'), read(H / 'external-check.json')
driver = read(H / 'actual-window-driver-result.json')
assert all(item['passed'] for item in (verification, replay, strong, release, review, external))
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
want = sha(H / 'window-plan.json')
assert sha(root / 'plan.json') == strong['plan_sha256'] == release['plan_sha256'] == want
assert sha(root / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == verification['release_sha256'] == external['release_sha256']
assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
assert len(external['scans']) == 2
assert all(not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values()) for scan in external['scans'])
assert read(H / 'external-check-exit.json')['actual_exit_code'] == 0
assert replay['exact_saved_CPU_replay'] and replay['artifact_hashes_reverified_after_replay']
assert replay['full_array_CPU_replay'] == review
assert len(strong['artifact_hashes']) == verification['artifact_hashes_verified'] == replay['artifact_hashes_verified']
for name, digest in strong['artifact_hashes'].items():
    assert sha(root / name) == digest, name
for name, digest in p['source_sha256'].items():
    assert sha(ROOT / name) == digest, name
for name, digest in p['analysis_source_sha256'].items():
    assert sha(ROOT / name) == digest, name
case = review['case_results']['numerical']
assert case['actual_GPU_launch_proven'] and case['exact_to_parent_bits'] and case['full_output_pairs'] == 263
assert case['encoded_operand_cases'] == 39 and case['timed_complete_arrays'] == 1344
assert case['FP64_rows_by_destination'] == [99840, 1480, 215040]
assert case['graph_contract'] == dict(graphs=3, nodes=34, edges=31, explicit_arguments=238)
events = [json.loads(line) for line in (root / 'numerical/fixture.stdout.jsonl').read_text().splitlines()]
pairs = [row for row in events if 'timing_round' in row]
assert pairs == case['timing']['all_pairs'] and len(pairs) == 14
assert all(row['timing_round'] == i and row['warmup'] is (i < 2) and row['first'] == i % 2
           and row['calls'] == 192 and row['conditioning_replays'] == 128 for i, row in enumerate(pairs))
measured = pairs[2:]
timing = durations(measured)
orders = {name: durations([row for row in measured if row['first'] == first])
          for name, first in [('AB', 0), ('BA', 1)]}
for actual, saved in [(timing, case['timing']['aggregate']), *[(orders[k], case['timing']['orders'][k]) for k in orders]]:
    assert all(math.isclose(value, saved[key], rel_tol=1e-10, abs_tol=1e-12) for key, value in actual.items())
faster = sum(row['candidate_ms'] < row['native_ms'] for row in measured)
assert faster == case['timing']['faster_pairs']
positive = timing['latency_delta_percent'] < 0 and all(row['latency_delta_percent'] < 0 for row in orders.values())
negative = timing['latency_delta_percent'] > 0 and all(row['latency_delta_percent'] > 0 for row in orders.values())
decision = ('NUMERICALLY_QUALIFIED_OPERATOR_POSITIVE' if positive else
            'NUMERICALLY_QUALIFIED_OPERATOR_REGRESSION' if negative else 'NUMERICALLY_QUALIFIED_OPERATOR_MIXED')
observations = read(root / 'case-0-numerical.observations.json')
cpu = max(row['sensors']['k10temp/temp1_input'] / 1000 for row in observations)
gpu = max(row['sensors']['amdgpu/temp1_input'] / 1000 for row in observations)
assert cpu <= 100
result = dict(label='R726', passed=True, decision=decision, retain_for_model_qualification=positive,
              actual_GPU_launch_proven=True, model_inference=False, model_performance_assessed=False,
              quality_assessed=False, normal_default_changed=False, private_option_enabled=False,
              minimum_gain_threshold=None, excluded_samples=0, MTP_optimization_paused=True,
              full_output_pairs=263, FP64_rows_by_destination=case['FP64_rows_by_destination'],
              encoded_operand_cases=39, timed_complete_arrays=1344, graph_contract=case['graph_contract'],
              timing=dict(aggregate=timing, orders=orders, faster_pairs=faster,
                          measured_pairs=12, declared_warmup_pairs=2, all_pairs=pairs),
              loaded_images=case['loaded_codeobjects'], artifact_hashes_verified=len(strong['artifact_hashes']),
              exact_saved_CPU_replay=True, external_retirement_passed=True,
              raw_arrays_collected_locally=True, raw_arrays_retained_remote=True,
              raw_array_uncompressed_bytes=p['array_archive_uncompressed_bytes'],
              raw_array_compressed_bytes=(root / 'numerical/arrays.bin.gz').stat().st_size,
              CPU_sampled_peak_C=cpu, GPU_sampled_peak_C=gpu, sampled_clocks_event_aligned=False,
              driver_elapsed_s=driver['elapsed_s'], plan_sha256=want,
              strong_sha256=verification['strong_sha256'], release_sha256=verification['release_sha256'],
              released_at=release['released_at'], GPU_work_remaining=False, future_grant=False,
              next=('Bind the exact qualified objects through the shared C17 ordinary-AR caller, then measure canonical original-model PP2048/TG128.'
                    if positive else 'Retain every timing/order and the unchanged native path; re-attribute the selected ordinary-AR critical path before another distinct candidate.'))
with (H / 'samples.csv').open('w', newline='') as output:
    fields = ['timing_round', 'warmup', 'first', 'calls', 'conditioning_replays', 'native_ms', 'candidate_ms']
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
prefix = 'HC-UP-SUBWAVE-COMPONENT-R726'
(H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
(ROOT / 'docs/development/validation/qwen-hc-up-subwave-component-r726-2026-11-05.json').write_bytes((H / 'result.json').read_bytes())
(D / (prefix + '-SAMPLES.csv')).write_bytes((H / 'samples.csv').read_bytes())
rows = '\n'.join(f"| {row['timing_round']} | {row['warmup']} | {row['first']} | {row['native_ms']:.8f} | {row['candidate_ms']:.8f} |" for row in pairs)
report = f'''<!-- SPDX-License-Identifier: MIT -->
# R726: complete HC-up subwave GPU comparison

{decision}. Complete operator latency is {timing['native_ms_per_call'] * 1000:.9f}
to {timing['candidate_ms_per_call'] * 1000:.9f} us/call
({timing['latency_delta_percent']:+.9f}%). Native-first AB
{orders['AB']['latency_delta_percent']:+.9f}%;candidate-first BA
{orders['BA']['latency_delta_percent']:+.9f}%;{faster}/12 measured pairs improve.
No gain floor or sample exclusion. This is synthetic operator latency,not
original-model PP/TG or task quality;no default artifact changes.

Original F16 weights10240x320,F32 low320,norm4x2560 and optional injection
remain. Native320blocks versus candidate160blocks,both256threads;the exact
ordered FMA/reduction and full F32 destinations are preserved. Both complete native/candidate
GPU modules, each with normal/witness functions, are captured and compared in
full against their predeclared exact images. No narrower inputs or new quantization.

All263 complete native/candidate output pairs match bit for bit. Independent
FP64 checks cover99840 mixed rows,1480 injection rows and215040 gate rows.
Twenty-three eager/changed-input cases,three actual graph replays,39operand
sets,three graphs/34nodes/238arguments/31edges and1344complete timed output
arrays pass. All16 timing weight banks are distinct. Fixture/reviewer/driver,
all{result['artifact_hashes_verified']} artifact hashes,unchanged saved CPU replay
and two external retirement scans pass. The entire292432200-byte raw archive
is retained remotely and locally(compressed{result['raw_array_compressed_bytes']}bytes).
The preparatory CPU-generated arrays are not substituted for these GPU arrays.

## Every timing sample

Each event spans192complete calls over16distinct matrices;each arm receives
128equal conditioning graph replays. The first two rounds are declared
warmups. All slow samples remain. first=0 is native-first,first=1 candidate-first.
Event totals below are milliseconds per192calls,not per-call latency.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
{rows}

[Every sample]({prefix}-SAMPLES.csv). Whole-command sampled CPU/GPU peaks
{cpu:.3f}/{gpu:.3f}C,CPU100C bound;driver{driver['elapsed_s']:.3f}s.
These sensors are not event-aligned clocks or proof of a bandwidth/cache cause.
Plan `{want}`;strong `{result['strong_sha256']}`;
release `{result['release_sha256']}` at{release['released_at']}.
Owned identities/groups absent,KFD empty,boot/model metadata and receipt links
verified. Owner-waived leases=[]/ports=[];no waived-lock or port-scan claim.
No build,installation,tuning,model mutation/hash/conversion,foreign cleanup or
future grant. MTP optimization remains paused.

Next:{result['next']}
'''
(D / (prefix + '.md')).write_text(report)
print(json.dumps(dict(passed=True, decision=decision, timing=timing, orders=orders, faster_pairs=faster)), flush=True)
