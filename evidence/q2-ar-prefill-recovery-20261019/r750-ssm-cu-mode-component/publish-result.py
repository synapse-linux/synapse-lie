# SPDX-License-Identifier: MIT
"""Publish complete SSM saved-output qualification without rewriting failures."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
run = H / p['label']
old = read(H / 'verification.json')
assert not old['passed'] and old['external_passed']
assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 1
assert read(run / 'numerical/fixture-exit.json')['actual_exit_code'] == 0
assert read(run / 'strong-closure.json')['independent_review_exit_code'] == 1
assert not read(run / 'independent-review.json')['passed']
replay = read(H / 'corrected-saved-CPU-replay.json')
assert read(H / 'corrected-saved-CPU-replay-exit.json')['actual_exit_code'] == 0
assert replay['passed'] and replay['artifact_hashes_reverified_after_replay']
assert not replay['numerical_oracles_modified'] and not replay['array_or_log_or_plan_bytes_modified']
assert sha(run / 'independent-review.json') == replay['original_frozen_review_sha256']
strong = read(run / 'strong-closure.json')
assert strong['artifact_hashes'] == replay['artifact_hashes_verified']
for name, digest in strong['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(run / name) == digest, name
q = replay['full_array_cpu_replay']
assert q['passed'] and q['exact_bits'] and q['guards']
assert q['full_array_pairs'] == 22 and q['fp64_witness_pairs'] == 44
assert q['private_full_array_pairs'] == 10 and q['native_tail_control_cases'] == 6
pairs = q['timing']['pairs']
assert len(pairs) == 8 and all(r['warmup'] == (i < 2) for i, r in enumerate(pairs))
measured = pairs[2:]
native = sum(r['native_ms'] for r in measured) / sum(r['calls'] for r in measured)
candidate = sum(r['candidate_ms'] for r in measured) / sum(r['calls'] for r in measured)
assert native == q['timing']['native_ms_per_call'] and candidate == q['timing']['candidate_ms_per_call']
orders = {}
for label, first in [('AB', 0), ('BA', 1)]:
    rows = [r for r in measured if r['first'] == first]
    n = sum(r['native_ms'] for r in rows) / sum(r['calls'] for r in rows)
    c = sum(r['candidate_ms'] for r in rows) / sum(r['calls'] for r in rows)
    orders[label] = dict(native_ms_per_call=n, candidate_ms_per_call=c, latency_delta_pct=(c / n - 1) * 100)
assert all(row['latency_delta_pct'] > 0 for row in orders.values())
assert all(r['candidate_ms'] > r['native_ms'] for r in measured)
B = E / 'r749-ssm-cu-mode-build-r2'
bp = read(B / 'masked-build-plan.json')
build = read(B / bp['label'] / 'workspace/build-receipt.json')
assert read(B / 'verification.json')['passed'] and build['actual_CTests'] == 6
audit = build['static_audit']
peaks = {'CPU': [], 'GPU': []}
for log in run.glob('*.observations.json'):
    for sample in read(log):
        for key, value in sample['sensors'].items():
            if 'temp' in key and key.endswith('_input') and type(value) is int:
                if key.startswith('k10temp/'): peaks['CPU'].append(value)
                if key.startswith('amdgpu/'): peaks['GPU'].append(value)
result = dict(passed=True, decision='NUMERICAL_GPU_PASS_COMPLETE_OPERATOR_SLOWER_KEEP_OFF',
    original_window_passed=False, original_frozen_review_exit_code=1,
    original_frozen_review_preserved=True, corrected_saved_CPU_replay_passed=True,
    correction='Temporary path aliases only; original reader/source/plan/arrays/log bytes unchanged',
    actual_GPU_fixture_exit_code=0, actual_HIP_compiled=True, actual_CTests=6,
    full_array_pairs=22, private_variant_full_array_pairs=10, native_tail_control_cases=6,
    FP64_witness_pairs=44, graph_replays=3, complete_timed_array_comparisons=48,
    numerical_negative_controls=q['negative_controls'], exact_bits=True,
    timing=dict(native_ms_per_call=native, candidate_ms_per_call=candidate,
        latency_delta_pct=(candidate / native - 1) * 100, faster_pairs=0,
        measured_pairs=6, predeclared_warmup_pairs=2, calls_per_arm=3,
        conditioning_calls_per_arm=24, distinct_weight_banks=3, orders=orders, all_pairs=pairs),
    artifact_hashes_verified=len(strong['artifact_hashes']),
    raw_arrays_retained_remote=True, raw_arrays_collected_locally=False,
    raw_array_archive_bytes=replay['raw_arrays_bytes'],
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=old['strong_sha256'],
    release_sha256=old['release_sha256'], release_at=read(run / 'release.json')['released_at'],
    external_retirement_passed=True, external_scans=2,
    scans_precede_saved_CPU_replay=True, CPU_peak_C=max(peaks['CPU']) / 1000,
    GPU_peak_C=max(peaks['GPU']) / 1000, CPU_replay_peak_C=replay['CPU_peak_mC'] / 1000,
    image_sha256=audit['image_sha256'], binary=build['binary'], ABI=audit['ABI'],
    model_inference=False, model_PP_TG_measured=False, quality_assessed=False,
    normal_default_changed=False, normal_selected='R718', candidate_enabled=False,
    Q8_positive_R746_unchanged=True, MTP_optimization_paused=True, future_grant=False)
(H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
with (D / 'SSM-CU-MODE-COMPONENT-R750-TIMES.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, lineterminator='\n', fieldnames=['round', 'warmup', 'order', 'calls',
        'native_ms_per_call', 'candidate_ms_per_call', 'latency_delta_pct'])
    writer.writeheader()
    for row in pairs:
        writer.writerow(dict(round=row['timing_round'], warmup=row['warmup'],
            order='AB' if row['first'] == 0 else 'BA', calls=row['calls'],
            native_ms_per_call=row['native_ms'] / row['calls'],
            candidate_ms_per_call=row['candidate_ms'] / row['calls'],
            latency_delta_pct=(row['candidate_ms'] / row['native_ms'] - 1) * 100))
validation = dict(result, evidence=str(H.relative_to(R)), result_sha256=sha(H / 'result.json'),
    saved_CPU_replay_sha256=sha(H / 'corrected-saved-CPU-replay.json'),
    build_verification_sha256=sha(B / 'verification.json'),
    original_failed_review_sha256=sha(run / 'independent-review.json'),
    report=str((D / 'SSM-CU-MODE-COMPONENT-R750.md').relative_to(R)))
(R / 'docs/development/validation/qwen-ssm-cu-mode-component-r750-2026-11-05.json').write_text(
    json.dumps(validation, indent=2) + '\n')
print(json.dumps(dict(passed=True, decision=result['decision'], timing=result['timing'],
    artifact_hashes_verified=result['artifact_hashes_verified'], CPU_peak_C=result['CPU_peak_C'],
    GPU_peak_C=result['GPU_peak_C'])))
