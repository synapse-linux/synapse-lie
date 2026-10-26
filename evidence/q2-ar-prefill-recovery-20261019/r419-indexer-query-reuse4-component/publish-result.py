# SPDX-License-Identifier: MIT
"""Publish the verified three-arm component result without model promotion."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def write_csv(path, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan, verified = read(H / 'window-plan.json'), read(H / 'verification.json')
    want = (H / 'window-plan.sha256').read_text().strip()
    assert sha(H / 'window-plan.json') == want
    assert verified['passed'] and verified['external_passed'] and verified['full_array_CPU_replay']
    assert verified['actual_launch_exit'] == 0
    assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
    run = H / plan['label']
    strong, release, review = [read(run / name) for name in
        ('strong-closure.json', 'release.json', 'independent-review.json')]
    assert strong['passed'] and release['passed'] and review['passed']
    assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(run / 'release.json') == verified['release_sha256']
    assert strong['plan_sha256'] == release['plan_sha256'] == review['plan_sha256'] == want
    for name, digest in strong['artifact_hashes'].items():
        if name != 'arrays.bin.gz':
            assert sha(run / name) == digest, name
    replay = read(H / 'remote-full-array-replay.json')
    assert replay['passed'] and replay['identical_to_frozen_review']
    assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
    assert replay['artifact_hashes_reverified_after_replay']
    assert replay['raw_arrays']['sha256'] == strong['artifact_hashes']['arrays.bin.gz']
    external = read(H / 'external-check.json')
    assert external['passed'] and len(external['scans']) == 2
    for name, digest in plan['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert review['exact_score_mask_bits'] and review['actual_loaded_images_exact']
    assert review['distinct_loaded_images'] == 3
    assert review['encoded_operand_records'] == 41 and review['full_array_comparisons'] == 164
    assert review['timed_full_array_comparisons'] == 1008
    assert [row['context'] for row in review['timing']] == [8192, 32768, 131072, 262144]
    summaries, samples = [], []
    for item in review['timing']:
        measured = item['rounds'][2:]
        assert len(item['rounds']) == 14 and len(measured) == 12
        assert all(row['warmup'] is False for row in measured)
        times = item['ms_per_complete_score_mark']
        summary = dict(context=item['context'], native_ms=times['native'],
            reuse_two_ms=times['reuse_two'], reuse_four_ms=times['reuse_four'],
            four_vs_two_latency_delta_percent=item['comparisons']['reuse_four_vs_reuse_two']['latency_delta_percent'],
            four_vs_two_favorable_rounds=item['comparisons']['reuse_four_vs_reuse_two']['favorable_rounds'],
            measured_rounds=12)
        for first in (True, False):
            selected = [row for row in measured if (row['order'].index(1) < row['order'].index(2)) is first]
            assert len(selected) == 6
            delta = (sum(row['reuse_four_ms'] for row in selected) /
                     sum(row['reuse_two_ms'] for row in selected) - 1) * 100
            summary['two_first_delta_percent' if first else 'four_first_delta_percent'] = delta
        summaries.append(summary)
        for row in item['rounds']:
            samples.append(dict(context=item['context'], round=row['timing_round'],
                warmup=row['warmup'], order='/'.join(map(str, row['order'])),
                complete_operators_per_arm=row['calls'], native_event_ms=row['native_ms'],
                reuse_two_event_ms=row['reuse_two_ms'], reuse_four_event_ms=row['reuse_four_ms']))
    assert len(samples) == 56
    observations = [row for path in run.glob('*.observations.json') for row in read(path)]
    cpu = [value / 1000 for row in observations for key, value in row['sensors'].items()
           if key.startswith('k10temp/temp') and key.endswith('_input')]
    gpu = [value / 1000 for row in observations for key, value in row['sensors'].items()
           if key.startswith('amdgpu/temp') and key.endswith('_input')]
    assert cpu and gpu and max(cpu) <= 100
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'INDEXER-QUERY-REUSE4.md'
    assert not report.exists()
    table, raw = directory/'INDEXER-QUERY-REUSE4.csv', directory/'INDEXER-QUERY-REUSE4-SAMPLES.csv'
    write_csv(table, summaries)
    write_csv(raw, samples)
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Complete indexer with four-query key reuse — R419', '',
        'Private synthetic component qualification of native, selected R406 two-query',
        'carry and four-query carry. Original F32 queries, exactly widened F16 keys,',
        'ordered F32 expressions, causal bounds and native rank/mark are unchanged.',
        'This result does not measure model PP/TG or select a new default.', '',
        '| Context | Current two-query ms | Four-query ms | Latency change | Favorable rounds | Two-first / four-first change |',
        '|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append('| {context} | {reuse_two_ms:.6f} | {reuse_four_ms:.6f} | {four_vs_two_latency_delta_percent:+.3f}% | {four_vs_two_favorable_rounds}/12 | {two_first_delta_percent:+.3f}% / {four_first_delta_percent:+.3f}% |'.format(**row))
    lines += ['', 'Every number includes the complete score plus original rank/mark graph.',
        'Four depths each have two predeclared warmups and 12 measured rounds,',
        'balanced over all six three-arm orders. Three input banks and four graph',
        'replays give 12 complete operators per arm/event interval. All warm/slow',
        'samples are retained. Reset, copying, canaries, checks, image capture and',
        'archive output occur outside the HIP event intervals.', '',
        'All 26 numerical cases, 41 full operand records, 164 full-array comparisons,',
        '1008 timed-array comparisons and three changed-input graph replays pass.',
        f"Independent full-row ranking checks {review['ranked_live_scores']:,} live scores and {review['mask_rows_checked']:,} mask rows.",
        f"There are {review['F32_FP64_witnesses']} F32/FP64 witnesses; maximum FP64 absolute residual is {review['FP64_max_abs']:.12g}.",
        'All score/mask bits match both controls, including causal boundaries,',
        'empty rows, all four-query tail residues, ties, cancellation and subnormal',
        'keys. Numerical GPU cases use the actual model ratio4; other ratios retain',
        'only the separate CPU ownership checks and are not newly GPU-qualified.', '',
        'Actual loaded storage matches all three distinct frozen expected images.',
        f"All {verified['artifact_hashes_verified']} artifact hashes and the unchanged frozen full-array CPU replay pass.",
        'The complete gzip operand/output archive stays hash-verified on .157;',
        'metadata/images are collected locally. No local full-array archive copy',
        'or original-model inference is claimed. Two external retirement scans pass.',
        f"CPU/GPU peaks are {max(cpu):.3f}/{max(gpu):.3f} C. Leases=[]/owner-waived-five-fds.", '',
        'Accept preparation of the shared model path. Preserve a single arithmetic',
        'body for two and four queries, exact current controls and native fallbacks.',
        'Then verify actual ordinary-prefill launches and complete corpus-walk',
        'PP2048/TG128 through256K. Synthetic operator gains are not model-throughput',
        'gains. Selected normal R406, ordinary decode and the MTP pause remain.',
        'No new quantization, F32 narrowing, task-quality result or bandwidth ceiling.', '',
        f"Plan `{want}`.", f"Strong `{verified['strong_sha256']}`; release `{verified['release_sha256']}`.", '',
        '[All 56 timing rounds](INDEXER-QUERY-REUSE4-SAMPLES.csv).',
        '[Source, numerical and closure receipt](../../../../../development/validation/qwen-indexer-query-reuse4-component-2026-10-26.json).']
    report.write_text('\n'.join(lines) + '\n')
    result = dict(schema='synapse-lie.indexer-query-reuse4-component-result.v1', passed=True,
        label=plan['label'], plan_sha256=want, component_qualified=True,
        accept_shared_model_preparation=True, model_default_changed=False,
        selected_reference='build/q2-indexer-carry-normal-r406',
        full_array_CPU_replay=True, actual_loaded_images_exact=True,
        measurements=summaries, full_frozen_review=review, verification=verified,
        raw_array_archive=replay['raw_arrays'], raw_array_archive_collected_locally=False,
        CPU_peak_C=max(cpu), GPU_peak_C=max(gpu),
        source_sha256=plan['source_sha256'], publication_source_sha256=sha(__file__),
        report=str(report.relative_to(R)), evidence=str(H.relative_to(R)),
        published_sha256={str(path.relative_to(R)):sha(path) for path in (report,table,raw)},
        model_inference=False, model_performance_assessed=False, task_quality_assessed=False,
        additional_quantization=False, F32_narrowed=False, MTP_optimization_paused=True,
        future_grant=False, leases=[], lease_policy='owner-waived-five-fds')
    receipt = R/'docs/development/validation/qwen-indexer-query-reuse4-component-2026-10-26.json'
    save(receipt, result)
    keep_path = R/'build/KEEP-CURRENT.json'
    keep = read(keep_path)
    keep['active_gpu_window'] = None
    keep['last_closed_gpu_window'] = dict(status='closed_verified_component_positive',
        label=plan['label'], plan_sha256=want, strong_sha256=verified['strong_sha256'],
        release_sha256=verified['release_sha256'], release_at=release['released_at'],
        external_scans=2, artifact_hashes_verified=verified['artifact_hashes_verified'],
        remaining_owned_work=False, result=str(receipt.relative_to(R)), result_sha256=sha(receipt),
        model_inference=False, model_default_changed=False, leases=[],
        lease_policy='owner-waived-five-fds', future_grant=False)
    keep['active_indexer_query_reuse4_r418'].update(status='R419 complete-operator GPU qualified; shared model preparation next',
        component_result=str(receipt.relative_to(R)), model_default_changed=False)
    save(keep_path, keep)
    current_path = H.parent/'CURRENT.json';current=read(current_path)
    current.update(latest_completed_block='R419 four-query indexer complete-operator GPU qualification positive atall4depths and all48rounds;29hashes/exact CPU replay/external retirement passed. Shared model integration and PP/TG pending.',
        latest_release=dict(label=plan['label'], strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],external_passed=True),
        latest_remote_window=dict(read(run/'admission.json'),label=plan['label'],status='released_external_verified_exact_CPU_replay_complete',leases=[],future_grant=False,
            strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],released_at=release['released_at']),
        owned_gpu_work_remaining=False, next='Existing P07: integrate GPU-qualified four-query scoring through shared bench/server with unchanged native fallbacks and DRY two/four body, then qualify actual launches and full256K corpus-walk PP2048/TG128. MTP paused.',
        r419=dict(report=str(receipt.relative_to(R)), component_qualified=True, model_default_changed=False, model_performance_pending=True))
    save(current_path,current)
    print(json.dumps(dict(passed=True, component_qualified=True, measurements=summaries, model_performance_assessed=False)))


if __name__ == '__main__':
    main()
