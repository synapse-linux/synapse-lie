# SPDX-License-Identifier: MIT
"""Publish the complete saved canonical curve after verified GPU retirement."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
DOC = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-MODEL256K-R870.md'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    assert not (H / 'analysis.json').exists(), 'No implicit result overwrite'
    p = read(H / 'window-plan.json')
    root, want = H / p['label'], sha(H / 'window-plan.json')
    v, ex = read(H / 'verification.json'), read(H / 'external-check.json')
    strong, release, review = (read(root / n) for n in
                              ['strong-closure.json', 'release.json', 'independent-review.json'])
    driver = read(H / 'actual-window-driver-result.json')
    assert v['passed'] and v['external_passed'] and ex['passed']
    assert strong['passed'] and release['passed'] and review['passed']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    assert sha(root / 'plan.json') == want == strong['plan_sha256'] == release['plan_sha256'] == review['plan_sha256']
    assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == v['release_sha256'] == ex['release_sha256']
    assert len(strong['artifact_hashes']) == v['artifact_hashes_verified']
    for name, pin in strong['artifact_hashes'].items():
        assert sha(root / name) == pin, name
    assert len(ex['scans']) == 2
    assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in ex['scans'])
    assert ex['boot_matches'] and ex['receipts_match'] and ex['model_metadata_unchanged']
    assert review['ABBA'] and review['all_samples_retained'] and review['excluded_samples'] == 0
    assert review['actual_original_model_frontiers'] == 768
    assert review['measured_frontiers'] == 512 and review['warmup_frontiers'] == 256
    assert review['all_actual_loaded_target_images_verified'] and review['all_original_weight_storage_unchanged']
    walk = module('saved_canonical_walk', root / 'walk-review.py')
    gate = module('saved_canonical_rates', root / 'review.py')
    samples = []
    for index, case in enumerate(p['case_specs']):
        points = walk.walk(root, str(index) + '-' + case['name'], p, None)
        assert points == review['runs'][index]['points']
        for point in points:
            samples.append(dict(case=case['name'], warmup=case['warmup'], measured=case['measured'],
                candidate=case['candidate'], context=point['context'], PP_tps=point['pp_tps'],
                AR_tps=point['tg_tps'], prefill_ns=point['prefill_ns'], decode_ns=point['decode_ns'],
                total_ns=point['total_ns'], checkpoint_capture_ns=point['checkpoint_capture_ns'],
                checkpoint_restore_ns=point['checkpoint_restore_ns'], snapshot_payload_bytes=point['snapshot_payload_bytes']))
    assert len(samples) == 768 and sum(x['measured'] for x in samples) == 512
    points = gate.rates(review['runs'], p)
    assert points == review['points'] and [x['context'] for x in points] == list(range(2048, 262145, 2048))
    flat = []
    for x in points:
        row = dict(context=x['context'], control_PP_tps=x['control']['PP'],
            candidate_PP_tps=x['candidate']['PP'], control_AR_tps=x['control']['AR'],
            candidate_AR_tps=x['candidate']['AR'], all_output_IDs_equal=x['all_output_IDs_equal'])
        for phase in ['PP', 'AR']:
            row[phase + '_delta_percent'] = x[phase + '_delta_percent']
            row[phase + '_positive_pairs'] = x[phase + '_positive_pairs']
            for pair in x['pairs'][phase]:
                row[phase + '_pair_' + pair['pair'] + '_delta_percent'] = pair['throughput_delta_percent']
        flat.append(row)
    for name, rows in [('all-samples.csv', samples), ('all-contexts.csv', flat)]:
        with (H / name).open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    peaks = {}
    for path in root.glob('*.observations.json'):
        for row in read(path):
            for key, value in row['sensors'].items():
                if key.startswith(('k10temp/', 'amdgpu/')) and 'temp' in key and key.endswith('_input'):
                    peaks[key] = max(peaks.get(key, -float('inf')), value / 1000)
    assert peaks and max(v for k, v in peaks.items() if k.startswith('k10temp/')) <= 100
    result = dict(passed=True, label=p['label'], plan_sha256=want,
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'], released_at=release['released_at'],
        artifact_hashes_verified=v['artifact_hashes_verified'], CPU_walk_replay_identical=True,
        actual_model_processes=6, actual_frontiers=768, measured_frontiers=512, warmup_frontiers=256,
        samples_retained=768, excluded_samples=0, ABBA=True, profiler_used=False, same_binary=True,
        points=flat, AR_positive_both_pair_contexts=[x['context'] for x in flat if x['AR_positive_pairs'] == 2],
        PP_negative_both_pair_contexts=[x['context'] for x in flat if x['PP_positive_pairs'] == 0 and x['PP_delta_percent'] < 0],
        all_measured_output_IDs_equal=review['all_measured_output_IDs_equal'], output_ID_gate=False,
        AR_dispatch_changed=True, PP_dispatch_unchanged=True, observed_peak_c=peaks,
        performance_assessed=True, quality_assessed=False, normal_default_changed=False,
        promotion_decision_pending=True, external_retirement_passed=True, future_grant=False,
        source_sha256=sha(Path(__file__)))
    with (H / 'analysis.json').open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    text = ['\n## Completed canonical comparison\n',
        'All six original-Q2 walks and independent review exit0. All768 samples',
        '(256 warmup,512 measured) and all128 context points are retained.',
        'The shared C17 frontend, PP2048/TG128, original physical input, cache0,',
        'snapshot/restore timing and duration aggregation follow the frozen plan.',
        'The selector changes ordinary-AR Q8 weight loads. PP is an unchanged',
        'dispatch guard; a PP timing difference alone is not an isolated kernel effect.\n',
        '| Context | Control PP | Hint PP | PP delta | Control AR | Hint AR | AR delta | AR faster pairs |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for x in flat:
        if x['context'] in [2048, 4096, 6144, 8192, 16384, 32768, 65536, 131072, 196608, 262144]:
            text.append(f"| {x['context']} | {x['control_PP_tps']:.3f} | {x['candidate_PP_tps']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control_AR_tps']:.5f} | {x['candidate_AR_tps']:.5f} | {x['AR_delta_percent']:+.4f}% | {x['AR_positive_pairs']}/2 |")
    text += ['', '[All128 context comparisons and both order pairs](' + os.path.relpath(H / 'all-contexts.csv', DOC.parent) + ').',
        '[All768 original samples including warmups](' + os.path.relpath(H / 'all-samples.csv', DOC.parent) + ').',
        'No minimum gain threshold or sample exclusion is used. Separate the',
        'observed aggregate deltas from pair spread and unchanged-path drift.',
        'Default selection remains unchanged pending the measured decision.',
        'All' + str(result['artifact_hashes_verified']) + ' hashes, exact saved-walk replay and two external retirement scans pass.',
        'Strong SHA256: `' + result['strong_sha256'] + '`.',
        'Release SHA256: `' + result['release_sha256'] + '` at `' + result['released_at'] + '`.',
        'Observed temperature peaks(C): `' + json.dumps(peaks, sort_keys=True) + '`.',
        'Full measured output-ID equality: `' + str(result['all_measured_output_IDs_equal']) + '`; diagnostic only.',
        'No quality, whole-goal completion or future-window grant follows from this benchmark.', '']
    with DOC.open('a') as out:
        out.write('\n'.join(text))
    (H / 'publication-checks.json').write_text(json.dumps(dict(passed=True,
        analysis_sha256=sha(H / 'analysis.json'), report_sha256=sha(DOC),
        actual_walk_replay_identical=True, complete_review_and_retirement_verified=True,
        source_sha256=sha(Path(__file__)), future_grant=False), indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in
        ['points', 'AR_positive_both_pair_contexts', 'PP_negative_both_pair_contexts']}))


if __name__ == '__main__':
    main()
