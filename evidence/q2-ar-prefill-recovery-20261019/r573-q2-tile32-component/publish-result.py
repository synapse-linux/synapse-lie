# SPDX-License-Identifier: MIT
"""Recompute every timing from saved records and retain the negative result."""
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


p = read(H / 'window-plan.json'); root = H / p['label']
v, driver, replay, external = (read(H / n) for n in ('verification.json', 'actual-window-driver-result.json',
    'remote-full-array-replay.json', 'external-check.json'))
s, release, review = (read(root / n) for n in ('strong-closure.json', 'release.json', 'independent-review.json'))
assert all(row['passed'] for row in (v, replay, external, s, release, review))
assert driver['actual_child_exit_code'] == v['actual_launch_exit'] == 0 and not driver['timeout'] and driver['error'] is None
assert s['commands'] == [dict(case='fixture', index=0, actual_exit_code=0)]
assert s['independent_review_exit_code'] == 0 and len(s['artifact_hashes']) == v['artifact_hashes_verified'] == 33
assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == v['release_sha256'] == external['release_sha256']
assert sha(root / 'plan.json') == sha(H / 'window-plan.json') == review['plan_sha256']
assert release['future_grant'] is False and release['lease_policy'] == 'owner-waived-five-fds'
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay'] and not replay['GPU_used']
assert replay['artifact_hashes_verified'] == s['artifact_hashes']
assert all(review[key] == value for key, value in replay['full_array_cpu_replay'].items())
for name, want in s['artifact_hashes'].items():
    if name != 'arrays.bin.gz': assert sha(root / name) == want, name
assert len(external['scans']) == 2 and all(not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values()) for row in external['scans'])
assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
events = [json.loads(line) for line in (root / 'fixture.jsonl').read_bytes().splitlines()]
assert len(events) == 102 and events[-1]['complete'] is True
assert events[-1]['cases'] == review['full_array_pairs'] == 48
assert review['encoded_FP64_witnesses'] == 1536
assert 2 * review['compared_bytes_per_arm'] + 32 * 48 == p['array_archive_uncompressed_bytes']
assert review['actual_graph_nodes'] == 11 and review['actual_graph_arguments'] == 108
assert sum(row['edges'] for row in review['graphs'].values()) == 4
samples = [row for row in events if row.get('timing')]
assert len(samples) == 32
table = []
for pattern in (7, 8):
    for scope in ('prepared', 'complete'):
        all_rows = [row for row in samples if row['pattern'] == pattern and row['scope'] == scope]
        assert [row['sample'] for row in all_rows] == list(range(8))
        measured = all_rows[2:]
        assert all(row['warmup'] == (row['sample'] < 2) for row in all_rows)
        native = statistics.mean(row['native_ms'] for row in measured)
        candidate = statistics.mean(row['candidate_ms'] for row in measured)
        delta = 100 * (candidate / native - 1)
        source = review['timing'][f'{pattern}-{scope}']
        assert all_rows == source['samples']
        for key, value in [('native_ms', native), ('candidate_ms', candidate), ('latency_delta_percent', delta)]:
            assert math.isclose(source[key], value, rel_tol=1e-12, abs_tol=1e-12)
        signs = [100 * (row['candidate_ms'] / row['native_ms'] - 1) for row in measured]
        assert all(value > 0 for value in signs) and source['favorable_pairs'] == 0
        strata = {}
        for order in ('AB', 'BA'):
            rows = [row for row in measured if row['order'] == order]
            assert len(rows) == 3
            a = statistics.mean(row['native_ms'] for row in rows)
            b = statistics.mean(row['candidate_ms'] for row in rows)
            strata[order] = 100 * (b / a - 1)
            assert strata[order] > 0
        table.append(dict(pattern=pattern, routing='uniform40' if pattern == 7 else 'skewed', scope=scope,
            native_ms=native, candidate_ms=candidate, latency_delta_percent=delta, favorable_pairs=0,
            measured_pairs=6, minimum_pair_delta_percent=min(signs), maximum_pair_delta_percent=max(signs),
            AB_delta_percent=strata['AB'], BA_delta_percent=strata['BA']))
csv_path = D / 'Q2-TILE32-R573-SAMPLES.csv'
with csv_path.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(samples[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(samples)
observations = sum((read(root / name) for name in ('case-0-fixture.observations.json', 'independent-review.observations.json')), [])
cpu = max(row['sensors'][key] / 1000 for row in observations for key in row['sensors'] if key.startswith('k10temp/temp'))
gpu = max(row['sensors'][key] / 1000 for row in observations for key in row['sensors'] if key.startswith('amdgpu/temp'))
assert cpu <= 100
record = dict(schema='synapse-lie.q2-tile32-component.v1', passed=True,
    decision='NUMERICAL_PASS_COMPONENT_REGRESSION_PRIVATE_ONLY', model_inference=False,
    numerical_GPU_qualified=True, quality_assessed=False, operator_performance_assessed=True,
    model_performance_assessed=False, normal_default_changed=False, MTP_paused=True,
    measured_rows=table, all_samples_retained=True, samples=32, no_minimum_gain_threshold=True,
    full_array_pairs=48, encoded_FP64_witnesses=1536, actual_graph_nodes=11,
    actual_graph_arguments=108, actual_graph_edges=4, changed_graph_replays=3,
    independent_full_array_CPU_replay=True, array_archive_uncompressed_bytes=p['array_archive_uncompressed_bytes'],
    artifact_hashes_verified=33, raw_arrays_retained_remote=replay['raw_arrays_paths'],
    raw_array_compressed_bytes=replay['raw_arrays_bytes'], raw_array_sha256=s['artifact_hashes']['arrays.bin.gz'],
    preparation_cost_scope='Complete includes the extra GPU descriptor preparation; both arms borrow the already prepared common routing bounds/native map. Prepared timings exclude extra preparation.',
    geometry_cost=dict(uniform=dict(native_descriptors=512, candidate_descriptors=1024),
        skewed=dict(native_descriptors=657, candidate_descriptors=803)),
    causal_hardware_reason_proven=False, static_resource_report='Q2-TILE32-R571-PREPARATION.md',
    CPU_peak_C=cpu, GPU_peak_C=gpu, CPU_limit_C=100,
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
    external_retirement_passed=True, released_at=release['released_at'], leases=[], lease_policy='owner-waived-five-fds',
    ports_checked=False, owned_GPU_work_remaining=False, future_grant=False,
    source_sha256=p['source_sha256'], review_sha256=sha(root / 'independent-review.json'),
    metadata_archive=dict(path=str((H / 'metadata.tar.gz').relative_to(R)), sha256=sha(H / 'metadata.tar.gz')),
    next='Retain native BN48; no unchanged BN32 model retry. Return to existing P01 current Q8-stored SSM projection intake, using retained tests and current153.688ms source/ISA/shape evidence to identify a distinct untested operand mechanism; no new GPU scope admitted.')
destination = R / 'docs/development/validation/qwen-q2-tile32-component-2026-10-29.json'
destination.write_text(json.dumps(record, indent=2) + '\n')
(H / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
report = ['<!-- SPDX-License-Identifier: MIT -->', '# Q2 BN32 complete operator — R573', '',
    'Complete synthetic original-format Q2 operator; no model throughput or task-quality result.',
    'The exact R572 client and original R571 numerical objects are unchanged. Native BN48 remains selected.', '',
    '| Routing | Timing scope | Native ms | BN32 ms | Latency change | Faster pairs |',
    '| --- | --- | ---: | ---: | ---: | ---: |']
for row in table:
    report.append(f"| {row['routing']} | {row['scope']} | {row['native_ms']:.6f} | {row['candidate_ms']:.6f} | +{row['latency_delta_percent']:.4f}% | 0/6 |")
report += ['', 'Each cell retains two warmup and six measured balanced AB/BA pairs, eight',
    'replays and equal conditioning per arm. Both orders regress in every cell;',
    'all24measured pairs lose. No outlier or minimum-gain filtering. The complete',
    'scope charges the additional GPU descriptor map; prepared scope measures',
    'the consumer only. Common routing preparation is already available to both.',
    '[All32warm/measured samples](Q2-TILE32-R573-SAMPLES.csv).', '',
    'All48complete parent/candidate output pairs are bit-identical.1536encoded FP64',
    'witnesses, all guards/stores, zero input, tails, empty experts,104entry refusals,',
    'three invalid-map snapshots and three changed-data graph replays pass.',
    'All11actual graph nodes/108arguments/four edges and three complete loaded',
    'images are checked. Frozen review and exact independent saved-array CPU replay',
    'exit0;33artifact hashes verify. The6,773,614,272uncompressed output bytes',
    'remain in the remote hash-verified archive; metadata is collected locally.', '',
    'The smaller tile increases descriptors512to1024for uniform40and657to803for',
    'the skewed synthetic routing. R571 also measured VGPR96to108 despite lower',
    'LDS. These are verified tradeoffs, not a proven hardware cause. There is no',
    'new quantization, original-model weight copy, model selector or occupancy claim.', '',
    'Keep this width variant private. No unchanged model retry is justified by',
    'these measured regimes; the broader P01 optimization remains open. Normal',
    'R509/R520 and the MTP pause are unchanged. The next intake returns to the',
    'current Q8-stored SSM projection and existing negative results before any new shader.', '',
    f"Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.",
    f"Released`{release['released_at']}`;CPU/GPUpeak{cpu:.3f}/{gpu:.3f}C.",
    'Two external owned PID/start/group and KFD scans, boot/modelstat/registry',
    'linkage pass. Leases=[]under owner waiver; no waived-lock or port check claim.',
    'No own GPU job/waiter/reservation or future grant remains.', '',
    '[Receipt](../../../../../development/validation/qwen-q2-tile32-component-2026-10-29.json).', '']
(D / 'Q2-TILE32-R573-COMPONENT.md').write_text('\n'.join(report))
current_path = H.parent / 'CURRENT.json'; current = read(current_path)
latest = dict(label=p['label'], plan_sha256=record['plan_sha256'], strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], workload_passed=True, independent_retirement_verified=True,
    actual_launch_exit=0, external_passed=True, status=record['decision'])
current.update(latest_completed_block='R573complete native48/private32 GPU arrays/FP64/graphs/images/timing/replay/33hashes/external closure;uniform+48.018% and skew+18.246%charged latency,native retained',
    latest_release=latest, latest_remote_window=latest, active_runtime=None, active_gpu_window=None,
    owned_gpu_work_remaining=False, current_work='R573closed negative;normalR509/R520 stay;return to current dominant P01 Q8SSM operand intake',
    next_action=record['next'], next=record['next'], next_available_safe_action=record['next'],
    current_goal_turn_classification='progress: committed R572qualification, executed R573once and independently verified complete negative operator timing and release',
    r573=dict(receipt=str(destination.relative_to(R)), sha256=sha(destination), decision=record['decision']))
current_path.write_text(json.dumps(current, indent=2) + '\n')
logs = sorted(H.glob('*.log')) + sorted(H.glob('*-thermal/command.log'))
logs += sorted(root.glob('*.log')) + sorted(root.glob('*.stderr'))
(H / 'logs.raw.json').write_text(json.dumps({str(path.relative_to(H)): dict(sha256=sha(path),
    encoding='base64', bytes=path.stat().st_size, data=base64.b64encode(path.read_bytes()).decode()) for path in logs}, indent=2) + '\n')
print(json.dumps(dict(passed=True, decision=record['decision'], measured_cells=table,
    artifact_hashes_verified=33, future_grant=False)), flush=True)
