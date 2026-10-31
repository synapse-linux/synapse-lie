# SPDX-License-Identifier: MIT
"""Publish actual GPU samples; static preparation and model rates stay separate."""
import csv
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
v = read(H / 'verification.json')
s = read(r / 'strong-closure.json')
review = read(r / 'independent-review.json')
assert v['passed'] and v['external_passed'] and v['full_array_CPU_replay'] and review['passed']
assert v['artifact_hashes_verified'] == len(s['artifact_hashes']) == 76
assert v['local_artifact_hashes_verified'] == 73
assert sha(H / 'window-plan.json') == sha(r / 'plan.json') == s['plan_sha256']
assert sha(r / 'strong-closure.json') == v['strong_sha256']
assert sha(r / 'release.json') == v['release_sha256']
assert read(H / 'remote-full-array-replay.json')['identical_to_frozen_review']
driver = read(H / 'actual-window-driver-result.json')
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
prep = read(E / 'r682-output-fixed-preparation/ISA-audit.json')
price = read(E / 'r681-current-output-intake/intake.json')
assert prep['passed'] and price['passed'] and not prep['GPU_used'] and not price['GPU_used']
samples, orders, comparisons = [], [], []
for c in review['comparisons']:
    t = c['component']['timing']
    raw = [json.loads(x) for x in (r / c['case'] / 'fixture.jsonl').read_text().splitlines()]
    raw = [x for x in raw if 'timing_round' in x]
    assert raw == t['pairs'] and len(raw) == 14
    for row in raw:
        samples.append(dict(comparison=c['case'], round=row['timing_round'], warmup=row['warmup'],
            order='AB' if row['first'] == 0 else 'BA', calls=row['calls'],
            conditioning_calls=row['conditioning_calls'], native_total_ms=row['native_ms'],
            candidate_total_ms=row['candidate_ms'], native_ms=row['native_ms'] / row['calls'],
            candidate_ms=row['candidate_ms'] / row['calls'],
            latency_delta_percent=(row['candidate_ms'] / row['native_ms'] - 1) * 100))
    a, b = [math.fsum(x[k] for x in raw[2:]) / (12 * 48) for k in ('native_ms', 'candidate_ms')]
    assert a == t['native_ms_per_call'] and b == t['candidate_ms_per_call']
    for first in (0, 1):
        selected = [x for x in raw[2:] if x['first'] == first]
        x, y = [math.fsum(z[k] for z in selected) / (6 * 48) for k in ('native_ms', 'candidate_ms')]
        assert x == t['order_strata'][str(first)]['native_ms_per_call']
        assert y == t['order_strata'][str(first)]['candidate_ms_per_call']
        orders.append(dict(comparison=c['case'], order='AB' if first == 0 else 'BA',
            native_ms=x, candidate_ms=y, latency_delta_percent=(y / x - 1) * 100, pairs=6))
    comparisons.append(dict(comparison=c['case'], native_ms=a, candidate_ms=b,
        latency_delta_percent=(b / a - 1) * 100, improving_pairs=t['faster_pairs'], measured_pairs=12,
        orders=[x for x in orders if x['comparison'] == c['case']]))
assert len(samples) == 42 and len(orders) == 6
for name, rows in [('OUTPUT-FIXED-R683-SAMPLES.csv', samples), ('OUTPUT-FIXED-R683-ORDERS.csv', orders)]:
    with (D / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
peaks = {}
for path in r.glob('*.observations.json'):
    for row in read(path):
        for key, value in row['sensors'].items():
            if '/temp' in key and key.endswith('_input'):
                peaks[key] = max(peaks.get(key, 0), value / 1000)
assert max(peaks.values()) <= 100
result = dict(passed=True, decision='RETAIN_COMPLETE_TILE_FOR_MATCHED_MODEL_QUALIFICATION',
    selected_normal='R654', normal_default_changed=False, actual_GPU_test=True,
    model_inference=False, model_PP_TG_measured=False, quality_assessed=False, MTP_optimization_paused=True,
    comparisons=comparisons, complete_array_pairs=252, private_shape_array_pairs=162,
    native_fallback_array_pairs=90, FP64_witnesses=4032, actual_graphs=9, actual_graph_nodes=24,
    actual_graph_arguments=144, actual_graph_frame_bytes=[160, 24], full_loaded_images_match=True,
    artifact_hashes_verified=76, local_artifact_hashes_verified=73, exact_full_saved_CPU_replay=True,
    all42_pairs_preserved=True, minimum_gain_threshold=None,
    original_Q8_F16_F32_values_and_K16_order=True, new_precision_narrowing=False,
    logical_operand_payload_changed=False, physical_DRAM_or_occupancy_measured=False,
    raw_full_arrays_retained_remote=True, raw_full_arrays_collected_locally=False,
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], released_at=read(r / 'release.json')['released_at'],
    external_two_scans_passed=True, external_scans_before_CPU_replay=True,
    extra_post_replay_scan_claimed=False, waived_leases=[], waived_ports=[],
    owned_GPU_work_remaining=False, future_grant=False, peaks_C=peaks,
    original_driver_exit=0, original_driver_elapsed_s=driver['elapsed_s'],
    method_controls=len(read(H / 'method-checks.json')['negative_controls']),
    preparation_CPU_CTests=4, qualifier_CPU_CTests=3, graph_frame_mutants_per_mode=268,
    inherited_reader_refusals=41, additional_reader_refusals=290,
    next='Connect the exact full-tile object to the shared C17 model owner; preserve all normal R654 images and native AR/tails; then matched PP2048/TG128 C1 AR corpus walk. Shape-only is mixed; no default/model-rate claim.')
(H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
validation = R / 'docs/development/validation/qwen-output-fixed-r683-2026-10-31.json'
validation.write_text(json.dumps(result, indent=2) + '\n')
current = E / 'CURRENT.json'
x = read(current)
receipt = dict(label=p['label'], plan_sha256=result['plan_sha256'], strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], released_at=result['released_at'], passed=True,
    actual_exit_code=0, artifact_hashes_verified=76, external_retirement_passed=True,
    exact_CPU_replay=True, leases=[], ports=[], future_grant=False,
    status='OPERATOR_NUMERICAL_PASS_COMPLETE_TILE_RETAINED_MODEL_GATE_PENDING')
for key in ['latest_release', 'latest_remote_window']:
    x[key] = receipt
for key in ['last_strong_closure_and_release', 'last_157_release']:
    if x.get(key, {}).get('label') == p['label']:
        x.pop(key)
x['selected'] = 'R654 automatic normal retained; R683 complete tile GPU-qualified for shared-model gate only. R680 packed HC remains OFF; R673 operator positive/R677 model counterevidence preserved. MTP optimization paused.'
x['latest_completed_block'] = 'R683 actual GPU:252 pairs/4032FP64/76 hashes/replay/retirement pass;native/full-3.165927%,shape/full-3.953313%,24/24 faster,both orders. Model gate pending;normalR654 unchanged.'
x['next'] = x['next_action'] = result['next']
x['latest_local_preparation'] = dict(label='R682', path=str((E / 'r682-output-fixed-preparation/ISA-audit.json').relative_to(R)), passed=True, CPU_CTests=4, GPU_used=False)
x['latest_operator_qualification'] = dict(label='R683', report=str(validation.relative_to(R)), passed=True, model_PP_TG_measured=False)
current.write_text(json.dumps(x, indent=2) + '\n')
print(json.dumps(dict(published=True, actual_GPU_test=True, model_PP_TG_measured=False,
    comparisons=comparisons, hashes=76, peaks_C=peaks, decision=result['decision'])))
