# SPDX-License-Identifier: MIT
"""Publish arithmetic only after the frozen R780 review, replay and release.

This file cannot change the admitted workload, its reviewer or its selection.
Profile intervals and unprofiled model rates remain separate observations.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
sys.path.insert(0, str(R / 'tools/qualification'))
from model_walk_rates import summarize


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write(name, value):
    (H / name).write_text(json.dumps(value, indent=2) + '\n')


def main():
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    driver = read(H / 'actual-window-driver-result.json')
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    verification = read(H / 'verification.json')
    assert verification['passed'] and verification['external_passed'] and verification['actual_launch_exit'] == 0
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert strong['passed'] and release['passed'] and strong['independent_review_exit_code'] == 0
    assert sha(root / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verification['release_sha256']
    replay = read(H / 'independent-exact-CPU-replay.json')
    assert replay['passed'] and replay['saved_review_exactly_reproduced']
    assert replay['saved_artifact_hashes_reverified_after_replay']
    assert plan['schema'] == 'synapse-lie.attention-uniform-keys-model256k.v1'
    assert plan['depths'] == list(range(2048, 262145, 2048))
    assert plan['same_binary'] and plan['same_executable_path'] and plan['normal_default_changed'] is False
    assert plan['candidate_is_normal_default'] is False and plan['variant_environment_variable']=='LIE_DIAG_ATTENTION_UNIFORM_KEYS'
    review = read(root / 'independent-review.json')
    assert review['passed'] and review['excluded_samples'] == 0
    assert review['actual_early_late_complete_chunk_attention_launches_verified']
    assert review['unchanged_other_dispatch_geometry_verified'] and review['loaded_selected_whole_images_verified']
    assert review['measured_frontiers'] == 512 and review['predeclared_warmup_frontiers'] == 256
    profiles = review['profiles']
    assert [item['candidate'] for item in profiles] == [False, True]
    assert all(item['target_calls'] == 1524 and item['actual_prefill_chunks'] == 128 for item in profiles)
    assert [sum(row['chunk_specialized_calls'] for row in item['chunks']) for item in profiles] == [0, 1524]
    assert [sum(row['specialized_early_calls'] for row in item['chunks']) for item in profiles] == [0, 372]
    assert all(sum(row['native_dense_calls'] for row in item['chunks']) == 12 for item in profiles)
    assert profiles[0]['decode_counts'] == profiles[1]['decode_counts']
    ledger = review['profile_ledgers'][0]
    assert ledger['closure_residual_ns'] == 0 and not ledger['performance_assessed']
    rates = summarize(review['runs'], plan['depths'])
    for calculated, frozen in zip(rates['per_context'], review['points'], strict=True):
        assert calculated['context'] == frozen['context']
        for phase in ('PP', 'AR'):
            for arm in ('control', 'candidate'):
                assert math.isclose(calculated[arm][phase], frozen[arm][phase], rel_tol=1e-13, abs_tol=1e-10)
            assert math.isclose(calculated[phase + '_delta_percent'], frozen[phase + '_delta_percent'], rel_tol=1e-13, abs_tol=1e-10)
    fields = ['case', 'candidate', 'performance_assessed', 'predeclared_process_warmup',
              'context', 'prefill_ns', 'decode_ns', 'pp_tps', 'tg_tps', 'total_ns',
              'checkpoint_capture_ns', 'checkpoint_restore_ns', 'snapshot_payload_bytes']
    with (H / 'samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for run in review['runs']:
            for point in run['points']:
                row = {key: run[key] for key in fields[:4]}
                row.update({key: point[key] for key in fields[4:]})
                writer.writerow(row)
    assert len(list(csv.DictReader((H / 'samples.csv').open()))) == 768
    order_rows = []
    for row in rates['context_orders']:
        for order in ('AB', 'BA'):
            order_rows.append(dict(context=row['context'], order=order, **row[order]))
    with (H / 'context-orders.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(order_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(order_rows)
    write('context-orders.json', dict(passed=True, rows=rates['context_orders'],
        PP_sign_counts=rates['context_order_sign_counts']['PP'], AR_sign_counts=rates['context_order_sign_counts']['AR']))
    write('profile-attribution.json', dict(performance_assessed=False,
        complete_signed_ledgers=review['profile_ledgers'],
        complete_profile_operator_times_ns={item['case']: item['target_ns'] for item in profiles},
        all_prefill_interval_totals={item['case']: item['prefill'] for item in profiles},
        per_chunk_operator_delta_ns=[dict(frontier=a['frontier'], control_ns=a['target_ns'],
            candidate_ns=b['target_ns'], delta_ns=b['target_ns'] - a['target_ns'])
            for a, b in zip(profiles[0]['chunks'], profiles[1]['chunks'], strict=True)],
        causal_resource_explanation_established=False, profile_timing_is_not_throughput=True))
    peaks = {}
    for path in root.glob('*.observations.json'):
        for row in read(path):
            for name, value in row['sensors'].items():
                if name.startswith(('k10temp/temp', 'amdgpu/temp')) and name.endswith('_input'):
                    device = name.split('/')[0]
                    peaks[device] = max(peaks.get(device, -999999), value)
    assert peaks['k10temp'] <= 100000
    run_rates = {}
    for run in review['runs'][2:]:
        run_rates[run['case']] = {phase: len(run['points']) * count * 1e9 / sum(point[key] for point in run['points'])
            for phase, key, count in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]}
    out = dict(passed=True, plan_sha256=sha(H / 'window-plan.json'),
        private_shared_core_model_functional_gate_passed=True, composition_matched_model_gate_passed=True,
        aggregate=rates['aggregate'], whole_curve_pair_delta_percent=rates['order_pair_delta_percent'],
        per_context=rates['per_context'], run_rates=run_rates,
        all_samples_preserved=True, excluded_samples=0, no_minimum_gain_cutoff=True,
        no_post_hoc_context_fit=True, ordinary_AR_dispatch_changed=False,
        profile_operator_delta_ns=profiles[1]['target_ns'] - profiles[0]['target_ns'],
        profile_span_delta_ns=ledger['interval_deltas_ns']['span_ns'],
        profile_kernel_delta_ns=ledger['interval_deltas_ns']['kernel_ns'],
        profile_timing_is_not_throughput=True, causal_resource_explanation_established=False,
        CPU_peak_C=peaks['k10temp'] / 1000, GPU_peak_C=peaks['amdgpu'] / 1000,
        selected_normal_changed=False, selection_decision_pending=True, quality_assessed=False,
        postprocessor_sha256=sha(Path(__file__)), arithmetic_source_sha256=sha(R / 'tools/qualification/model_walk_rates.py'),
        future_grant=False)
    write('analysis.json', out)
    print(json.dumps(dict(passed=True, aggregate=out['aggregate'],
        pair_changes=out['whole_curve_pair_delta_percent'], complete_contexts=len(out['per_context']))), flush=True)


if __name__ == '__main__':
    main()
