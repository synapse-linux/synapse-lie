# SPDX-License-Identifier: MIT
"""Publish every matched Q8 cell and retain selective positives without promotion."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

H = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    verified = read(H / 'verification.json')
    replay = read(H / 'local-full-array-replay.json')
    assert verified['passed'] and verified['external_passed'] and verified['actual_GPU_qualification']
    assert replay['passed'] and replay['identical_to_frozen_review'] and replay['input_artifact_hashes_reverified'] == 29
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    review = read(root / 'independent-review.json')
    assert review['passed'] and review['full_output_pairs'] == 594 and review['full_FP64_rows'] == 204408
    assert sha(root / 'independent-review.json') == replay['independent_review_sha256']
    assert sha(root / 'numerical/arrays.bin.gz') == replay['archive_sha256']
    external = read(H / 'external-check.json')
    assert external['passed'] and external['model_metadata_unchanged']
    assert external['release_sha256'] == verified['release_sha256']
    assert sha(root / 'strong-closure.json') == verified['strong_sha256']
    assert sha(root / 'release.json') == verified['release_sha256']
    rows, rounds = [], []
    for cell in review['case_results']['numerical']['log']['timing']:
        measured = [sample for sample in cell['all_rounds'] if not sample['warmup']]
        assert len(measured) == 12 and len(cell['all_rounds']) == 14
        parent = [sample['native_ms'] / sample['calls_per_arm'] for sample in measured]
        candidate = [sample['candidate_ms'] / sample['calls_per_arm'] for sample in measured]
        assert math.isclose(statistics.mean(parent), cell['native_ms_per_call'], rel_tol=1e-12)
        assert math.isclose(statistics.mean(candidate), cell['candidate_ms_per_call'], rel_tol=1e-12)
        both_orders = all(row['latency_delta_percent'] < 0 for row in cell['order_strata'])
        if cell['latency_delta_percent'] < 0 and both_orders:
            decision = 'retain_selective_positive_for_runtime_and_model_qualification'
        elif all(row['latency_delta_percent'] > 0 for row in cell['order_strata']):
            decision = 'retain_native_for_this_measured_envelope'
        else:
            decision = 'mixed_order_observation_no_promotion'
        row = dict(M=cell['m'], K=cell['k'], route='graph' if cell['graph'] else 'eager',
            measured_pairs=12, improving_pairs=cell['improving_pairs'],
            native_us=1000 * cell['native_ms_per_call'], candidate_us=1000 * cell['candidate_ms_per_call'],
            latency_delta_percent=cell['latency_delta_percent'],
            paired_median_latency_delta_percent=statistics.median((b / a - 1) * 100 for a, b in zip(parent, candidate, strict=True)),
            native_min_us=1000 * min(parent), native_max_us=1000 * max(parent),
            native_coefficient_of_variation_percent=statistics.pstdev(parent) / statistics.mean(parent) * 100,
            first_native_delta_percent=cell['order_strata'][0]['latency_delta_percent'],
            first_candidate_delta_percent=cell['order_strata'][1]['latency_delta_percent'],
            both_order_strata_faster=both_orders, decision=decision)
        rows.append(row)
        rounds.extend(cell['all_rounds'])
    assert len(rows) == 12 and len(rounds) == 168
    positives = [row for row in rows if row['both_order_strata_faster'] and row['latency_delta_percent'] < 0]
    assert {(row['M'], row['K'], row['route']) for row in positives} == {
        (2560, 640, 'graph'), (512, 2560, 'graph'), (128, 2560, 'eager'), (128, 2560, 'graph')}
    peaks = {}
    for filename in ['case-0-numerical.observations.json', 'independent-review.observations.json']:
        for observation in read(root / filename):
            for key, value in observation['sensors'].items():
                if key.startswith(('amdgpu/', 'k10temp/')) and 'temp' in key and type(value) is int:
                    peaks[key] = max(peaks.get(key, value), value)
    with (H / 'timing-cells.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (H / 'timing-rounds.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rounds[0]))
        writer.writeheader()
        writer.writerows(rounds)
    result = dict(schema='lie.q8-generic-cu-operator-result.v1', passed=True,
        plan_sha256=sha(H / 'window-plan.json'), artifact_hashes_verified=29,
        numerical_reference_pairs=90, full_FP64_rows=204408, full_output_pairs=594,
        timed_output_pairs=504, graphs=21, graph_nodes=54, graph_edges=33,
        changed_input_graph_replays=27, all_timing_rows_retained=168,
        actual_loaded_native_and_CU_images=review['case_results']['numerical']['actual_loaded_images'],
        local_complete_array_replay_identical=True, thermal_peaks_mc=peaks,
        timing_scope='One Q8 consumer call over already-encoded fixed Q8_0/Q8_1 operands; conditioning/three banks and eager/graph routes; no quantizer/model timing',
        cells=rows, selective_positive_followup=positives,
        global_CU_promotion=False, phase_shape_route_selective_followup_preserved=True,
        production_dispatch_changed=False, normal_artifact_promoted=False,
        runtime_graph_context_availability_in_common_dense_selector='not yet verified',
        per_operation_HIP_capture_query_added=False,
        no_minimum_gain_threshold_applied=True, current_model_performance_or_quality_assessed=False,
        source_traffic_as_physical_bandwidth_or_ceiling=False,
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
        external_retirement_passed=True, model_metadata_unchanged=True, future_grant=False,
        input_sha256={str(path.relative_to(H)): sha(path) for path in [H / 'window-plan.json',
            H / 'verification.json', H / 'local-full-array-replay.json', root / 'independent-review.json',
            root / 'numerical/fixture.stdout.jsonl', root / 'numerical/arrays.bin.gz', H / 'external-check.json']})
    with (H / 'analysis.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Generic Q8 CU operator R806', '',
        'GPU arrays/graphs/loaded native and CU images and independent CPU replay pass.',
        'All 29 artifacts, 594 output records and 168 timing rows are retained.',
        'Negative latency delta means faster. No model PP/TG or default promotion.', '',
        '| M | K | Route | Native us | CU us | Latency delta % | Faster pairs / 12 |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['M']} | {row['K']} | {row['route']} | {row['native_us']:.6f} | {row['candidate_us']:.6f} | {row['latency_delta_percent']:+.6f} | {row['improving_pairs']} |")
    lines += ['', 'Four cells improve in both order strata and remain selective follow-ups.',
        'This includes very small gains; they are retained without a size threshold.',
        'Some gains are smaller than the parent sample spread: a current-model test',
        'is required before promotion. Graph-only gains need an existing runtime',
        'capture-context contract; no extra per-operation HIP status query is added.',
        'The selected normal R757 path remains unchanged. Large-cell regressions',
        'prevent global CU selection; they do not discard the selective positives.', '',
        'Next measured-cost target: the already prepared Q2 feature64 prefill',
        'qualifier, while preserving these Q8 selective integration/model gates.']
    with (H / 'result-summary.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps(dict(passed=True, measured_cells=12, retained_timing_rows=168,
        selective_positive_cells=len(positives), model_performance_measured=False, default_promoted=False)))


if __name__ == '__main__':
    main()
